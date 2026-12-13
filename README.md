# Demand-Driven Inventory and Markdown Planning for H&M Using Apache Spark

CS-GY 6513 Big Data, Section C, Fall 2026: Akshath Mahajan, Dhriti Vaidya, Tirth Patel.

- **Scope:** the proposal is [`avm6288_dv2567_tjp6844_Project_Proposal.pdf`](avm6288_dv2567_tjp6844_Project_Proposal.pdf). Everything is organised by its five objectives.
- **Results:** each notebook answers one objective. The charts and tables they save are in `reports/`.
- **Run times:** one script runs them all on NYU Dataproc, see [the steps below](#run-times-on-nyu-dataproc).

## Layout

```
preprocessing/       raw CSVs -> the tables everything else uses
  preprocess.py      clean Parquet -> star schema -> summary tables, one SQL query per table
  quality_report.py  prints the numbers behind what we say about the data (run after preprocess)
notebooks/           one notebook per proposal objective
performance/         the speed experiments on NYU Dataproc
  run_all.sh         runs all of them: 1, 2 and 4 workers, MapReduce vs Tez vs Spark, CSV vs Parquet,
                     training the models, pandas vs Dask vs Spark
  make_plots.py      draws the run time charts
tools/               what the rest shares
  config.py          paths, week numbering, get_spark()
  plotting.py        Matplotlib style and colours
  run_notebook.py    runs notebooks in place, dropping Spark's log noise
reports/
  figures/, tables/  saved by the notebooks, named obj1_ to obj5_. figures/ also has the run time
                     charts and the report's diagrams (edit report_diagrams.drawio in draw.io)
data/                not in git: raw/, clean/, warehouse/
```

| Objective | Notebook |
|---|---|
| 1. What sells best, and when does it peak? | `objective1_best_sellers_and_peaks` |
| 2. How far ahead of the peak to stock? | `objective2_when_to_stock` |
| 3. How often to restock fast and slow sellers? | `objective3_how_often_to_restock` |
| 4. What sells only in season, and when to discount it? | `objective4_seasonal_goods_and_markdowns` |
| 5. Do price cuts raise sales, and can a model beat last year's figure? | `objective5_price_cuts_and_forecasting` |

Objectives 2, 3 and 5 use the season labels that objective 4 saves in `reports/tables/obj4_season_labels.csv` (in git, so they run in any order).

## Setup

1. **Python environment**

   ```bash
   uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt
   ```

   or `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

2. **Java 17, 21 or 25.** Check with `java -version`. If you don't have one of these, on a Mac run:

   ```bash
   brew install openjdk@17
   export JAVA_HOME=$(brew --prefix openjdk@17)   # add this line to ~/.zshrc to keep it
   ```

3. **Data:** put `transactions_train.csv`, `articles.csv` and `customers.csv` in `data/raw/`. Get them from either:
   - Tirth's SharePoint `Dataset` folder (byte-identical to Kaggle), or
   - Kaggle: `kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f <file>`.

4. **Build the warehouse** (about a minute each on a laptop):

   ```bash
   .venv/bin/python -m preprocessing.preprocess       # writes data/clean/ and data/warehouse/
   .venv/bin/python -m preprocessing.quality_report   # prints the counts we quote about the data
   ```

   `preprocessing/preprocess.py` reads top to bottom: each table is one commented Spark SQL query,
   in the order they run.

## Run times on NYU Dataproc

Only needed to repeat the run times. `performance/run_all.sh` runs every test 3 times, and we report the median.

1. **Log in and clone.** Open https://dataproc.hpc.nyu.edu/ssh with your NYU account, then:

   ```bash
   git clone https://github.com/Akshath-Mahajan/big-data-final-project.git
   ```

   The repo is private. When git asks for a password, paste a GitHub personal access token (GitHub > Settings > Developer settings), not your GitHub password.

2. **Python packages**

   ```bash
   export PATH=/opt/conda/default/bin:$HOME/.local/bin:$PATH    # the cluster's Python, and what we install
   python3 -m pip install --user nbconvert ipykernel matplotlib pandas kaggle
   ```

3. **Data.** Put the three CSVs on HDFS, in `/user/<netid>/hm/raw/`. Use either way:

   - **Kaggle (easiest).** Accept the rules on the [competition page](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules) and create an API token in Kaggle's settings. Save it on Dataproc: run the first line, paste the token, press Enter, then Ctrl-D.

     ```bash
     mkdir -p ~/.kaggle && cat > ~/.kaggle/access_token
     chmod 600 ~/.kaggle/access_token
     ```

     Then download the files and copy them to HDFS:

     ```bash
     hdfs dfs -mkdir -p /user/$USER/hm/raw
     mkdir -p /tmp/$USER-hm && cd /tmp/$USER-hm
     for f in transactions_train articles customers; do
       kaggle competitions download -c h-and-m-personalized-fashion-recommendations -f $f.csv
       [ -e $f.csv.zip ] && unzip $f.csv.zip      # Kaggle zips the big files
       hdfs dfs -put $f.csv /user/$USER/hm/raw/
     done
     cd && rm -r /tmp/$USER-hm
     ```

   - **Upload them yourself.** Upload the three CSVs at https://dataproc.hpc.nyu.edu/ingest (other users of the cluster can see files there for 2 days), then copy them to HDFS:

     ```bash
     hdfs dfs -mkdir -p /user/$USER/hm/raw
     for f in transactions_train articles customers; do
       hadoop distcp gs://nyu-dataproc-hdfs-ingest/$f.csv /user/$USER/hm/raw/
     done
     ```

   `hdfs dfs -ls /user/$USER/hm/raw` should now list all three.

4. **Run it** from the repo folder. It takes most of a night, and tmux keeps it going when you log off.

   ```bash
   tmux new -s hm
   bash performance/run_all.sh 2>&1 | tee run.log
   ```

   Every line should end in `ok`, except `memory_limit pandas`, which should say `killed`: that is the 3 GB limit we report. Leave tmux with Ctrl-B then D, and come back with `tmux attach -t hm`.

5. **Download the results.** When `run.log` says `Done`, use the **Download File** button on the SSH page to get `big-data-final-project/performance_results.tar.gz`.

6. **Draw the charts** on your laptop, from the repo folder:

   ```bash
   mkdir -p performance/results && tar xzf ~/Downloads/performance_results.tar.gz -C performance
   .venv/bin/python -m performance.make_plots   # writes reports/figures/runtime_*.png
   ```

If something goes wrong:

- **To stop everything:** `tmux kill-session -t hm`, then `yarn application -list` and `yarn application -kill <id>` for anything still running.
- **`Initial job has not accepted any resources`:** the cluster is adding machines. Spark waits up to 10 minutes for them, and that wait is recorded separately.
- **Hive can't find your database:** it should be named like your login, `<netid>_nyu_edu`. If it isn't, put `HIVE_DB=<name>` in front of `bash`.

## Using the warehouse in a notebook

```python
import sys; sys.path.insert(0, "..")
from tools.config import get_spark, register_views
from tools import plotting as P

spark = get_spark()
register_views(spark)          # fact_sales, dim_*, ptype_week, article_week, ...
P.use_style()
df = spark.sql("SELECT * FROM ptype_week WHERE is_major_ptype").toPandas()
```

To see what is in a table, read its query in `preprocessing/preprocess.py`.
Before committing a notebook, re-run it top to bottom with `.venv/bin/python tools/run_notebook.py notebooks/<name>.ipynb`.
Spark 4 runs SQL in ANSI mode, so `x / 0` raises an error: use `try_divide(x, y)` when the denominator can be 0.
