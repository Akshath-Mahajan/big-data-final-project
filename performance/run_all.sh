#!/bin/bash
# Runs every timing for the report on NYU Dataproc. First do the setup in README.md
# (Python packages, and the raw CSVs on HDFS).
#
#   bash performance/run_all.sh          # everything, 3 rounds
#
# One worker has 4 cores and 8 GB of memory. A setup is written <workers>x<cores>:
#   1x4 2x4 4x4   1, 2 and 4 workers. They are always the same size.
# The master node only starts the jobs. All the work happens on the workers.

cd "$(dirname "$0")/.."
ROUNDS=${ROUNDS:-3}
HIVE="beeline -u jdbc:hive2://localhost:10000/${HIVE_DB:-$USER} -n $USER --hiveconf hive.query.results.cache.enabled=false"
OUT=performance/results
LOCAL=/tmp/$USER-hm
mkdir -p $OUT/logs $LOCAL

# use the cluster's Spark, and keep our data on HDFS
export PATH=/opt/conda/default/bin:$HOME/.local/bin:$PATH
export SPARK_HOME=/usr/lib/spark
export PYTHONPATH=$SPARK_HOME/python:$(ls $SPARK_HOME/python/lib/py4j-*.zip)
export HM_DATA_DIR=hdfs:///user/$USER/hm
# The master node allows 3 GB per user. Java uses up to 1 GB more than we give it here, and
# the notebook needs some too. Java also sets aside memory per core, so we limit that as well.
export HM_DRIVER_MEMORY=1g MALLOC_ARENA_MAX=2

# ------------------------------------------------------------------ helpers

# use <setup>: e.g. "use 2x4" asks for 2 workers with 4 cores each
use() { export HM_WORKERS=${1%x*} HM_CORES=${1#*x}; }

# timed <step> <setup> <command>: run a command, log it, add a line to timings.csv
# wait = how long Spark took to start (get_spark prints it), work = everything after that
timed() {
  log=$OUT/logs/$1_$2_$round.log
  start=$(date +%s)
  timeout 1h "${@:3}" > $log 2>&1
  case $? in 0) status=ok ;; 137) status=killed ;; *) status=failed ;; esac
  total=$(( $(date +%s) - start ))
  wait=$(grep -oP 'ready in \K[0-9]+' $log | head -1)
  cores=$(grep -oP '[0-9]+(?= cores on)' $log | head -1)
  machines=$(grep -oP '[0-9]+(?= machine)' $log | head -1)
  echo "$1,$2,$round,$machines,$cores,${wait:-0},$(( total - ${wait:-0} )),$status" >> $OUT/timings.csv
  echo "$(date +%T)  round $round  $1 $2: ${total}s $status"
}

# ------------------------------------------------------------------ set up

# The 3 GB test needs a local copy of the sales, because pandas can't read HDFS directly,
# and its own Python environment, so that installing Dask can't change the cluster's.
SALES=$LOCAL/transactions_train.csv
[ -e $SALES ] || hdfs dfs -get $HM_DATA_DIR/raw/transactions_train.csv $SALES
python3 -m venv $LOCAL/venv
$LOCAL/venv/bin/pip install -q "dask[dataframe]" "pandas<3"

# what are we running on?
{ java -version; python3 --version; spark-submit --version; hive --version
  nproc; free -g; systemctl show user-$(id -u).slice -p MemoryMax
  yarn node -list -showDetails; } > $OUT/environment.txt 2>&1

# ------------------------------------------------------------------ run

# One run that doesn't count. The machines keep recently read files in memory, so without
# it the very first job would be the only one reading the raw data from disk.
round=warmup
use 4x4
timed preprocess 4x4 python3 -m preprocessing.preprocess

# From here on it counts. Each round runs every job once (round robin), so a busy spell
# on the cluster can't slow down all three runs of the same job.
echo "step,setup,round,machines,cores,wait,work,status" > $OUT/timings.csv
echo "query,engine,format,round,seconds" > $OUT/queries.csv
echo "step,round,seconds,error_1_week,error_4_weeks" > $OUT/models.csv

for round in $(seq $ROUNDS); do
  yarn node -list > $OUT/logs/nodes_$round.log 2>&1

  # 1. the whole pipeline on every setup: preprocessing, then the five notebooks
  for setup in 1x4 2x4 4x4; do
    use $setup
    timed preprocess $setup python3 -m preprocessing.preprocess
    # daily_channel is the last table it writes, and the notebooks need the tables
    hdfs dfs -test -e $HM_DATA_DIR/warehouse/daily_channel/_SUCCESS ||
      { echo "Preprocessing failed, see $OUT/logs"; exit 1; }
    for nb in notebooks/objective*.ipynb; do
      timed $(basename $nb | cut -d_ -f1) $setup python3 -m nbconvert --to markdown --execute --stdout $nb
    done
  done

  # 2. three queries in Hive on MapReduce, Hive on Tez, and Spark. Each engine runs a small
  #    warm-up query first, so that none of them is timed while it is still starting.
  #    Hive decides by itself how many tasks to run at once; its logs say how many it used.
  $HIVE --hivevar data=$HM_DATA_DIR -f performance/hive_tables.sql > $OUT/logs/hive_tables_$round.log 2>&1
  cat performance/queries/{warmup,weekly,types,month}.sql > $LOCAL/queries.sql
  for engine in mr tez; do
    timed hive $engine $HIVE --hiveconf hive.execution.engine=$engine -f $LOCAL/queries.sql
    # beeline prints "105 rows selected (34.1 seconds)" after each query; the first is the warm-up
    seconds=($(grep -oP 'selected \(\K[0-9.,]+' $log | tr -d ,))
    echo "weekly,hive-$engine,parquet,$round,${seconds[1]}
types,hive-$engine,parquet,$round,${seconds[2]}
month,hive-$engine,parquet,$round,${seconds[3]}" >> $OUT/queries.csv
  done
  use 4x4
  timed spark_queries 4x4 python3 -m performance.query_performance $OUT/queries.csv $round

  # 3. three steps towards a faster forecast, each changing one thing (see model_comparison.py)
  for step in baseline at_once coalesce; do
    timed model_$step 4x4 python3 -m performance.model_comparison $step $OUT/models.csv $round
  done

  # 4. the same job in pandas, Dask and Spark, inside the master node's 3 GB
  for tool in pandas dask spark; do
    timed memory_limit $tool $LOCAL/venv/bin/python performance/memory_limit.py $tool $SALES
  done

  # pack up after every round, so there is something to download early
  hdfs dfs -du -h $HM_DATA_DIR > $OUT/sizes.txt
  cp -r reports/tables $OUT/
  tar czf performance_results.tar.gz -C performance results
  echo "$(date +%T)  round $round done"
done
rm -r $LOCAL
echo "Done. Download $PWD/performance_results.tar.gz"
grep -E "failed|killed" $OUT/timings.csv
