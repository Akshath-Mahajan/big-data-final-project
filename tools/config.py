"""Shared paths, project conventions and the Spark session.

Everything that reads or writes the H&M data imports from here, so every
notebook uses the same week numbering, paths and Spark settings.
"""

import os
import time
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# The data folder is data/ on a laptop, or a folder on HDFS when HM_DATA_DIR is
# set (e.g. hdfs:///user/<netid>/hm). Plain strings, because Path breaks hdfs://.
DATA_DIR = os.environ.get("HM_DATA_DIR", str(REPO_ROOT / "data"))
RAW_DIR = f"{DATA_DIR}/raw"
CLEAN_DIR = f"{DATA_DIR}/clean"
WAREHOUSE_DIR = f"{DATA_DIR}/warehouse"

RAW_FILES = {
    "transactions": f"{RAW_DIR}/transactions_train.csv",
    "articles": f"{RAW_DIR}/articles.csv",
    "customers": f"{RAW_DIR}/customers.csv",
}

# ---------------------------------------------------------------- conventions
FIRST_DATE = date(2018, 9, 20)
LAST_DATE = date(2020, 9, 22)
# Weeks run Wednesday to Tuesday. 2018-09-19 is a Wednesday, so week 0 is
# 20-25 Sep 2018 (6 days) and week 104 is 16-22 Sep 2020 (complete).
WEEK_ORIGIN = "2018-09-19"

MAJOR_PTYPE_MIN_UNITS = 30000   # product types used for seasonality/forecasting
REF_PRICE_QUANTILE = 0.95       # reference price = article's 95th-percentile price
PRICE_OUTLIER_LOW = 0.10        # price < 10% of reference price  -> flagged
PRICE_OUTLIER_HIGH = 1.50       # price > 150% of reference price -> flagged

# Warehouse tables, in the order they are built.
DIMENSIONS = ["dim_date", "dim_article", "dim_customer"]
FACTS = ["fact_sales"]
AGGREGATES = ["ptype_week", "article_week", "dept_week", "colour_month",
              "ptype_month", "daily_channel"]
WAREHOUSE_TABLES = DIMENSIONS + FACTS + AGGREGATES


def week_sql(col: str = "t_dat") -> str:
    """Spark SQL expression for the project week number of a date column."""
    return f"CAST(FLOOR(DATEDIFF({col}, DATE'{WEEK_ORIGIN}') / 7) AS INT)"


def table_path(name: str) -> str:
    return f"{WAREHOUSE_DIR}/{name}"


# ---------------------------------------------------------------- Spark
def get_spark(app_name: str = "hm-pipeline"):
    """Start Spark, on one machine or on a cluster.

    One machine (default): every core of this machine, up to HM_DRIVER_MEMORY
    of memory (default 8g).
    Cluster: set HM_WORKERS (e.g. 4) to run on YARN with that many workers
    (Spark calls them executors). A worker has 4 cores and 8 GB of memory, about
    the size of a laptop. HM_CORES=8 asks for a worker twice as big, with 16 GB.
    """
    from pyspark.sql import SparkSession

    start = time.time()
    builder = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.submit.deployMode", "client")  # the driver stays in this Python process
        .config("spark.driver.memory", os.environ.get("HM_DRIVER_MEMORY", "8g"))
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.showConsoleProgress", "false")
    )
    workers = os.environ.get("HM_WORKERS")
    if workers:
        cores = int(os.environ.get("HM_CORES", "4"))
        builder = (
            builder.master("yarn")
            .config("spark.executor.instances", workers)
            .config("spark.executor.cores", cores)
            .config("spark.executor.memory", f"{2 * cores}g")
            # Keep the number of workers fixed, and wait (up to 10 minutes) until
            # they have all started, so that run times can be compared.
            .config("spark.dynamicAllocation.enabled", "false")
            .config("spark.scheduler.minRegisteredResourcesRatio", "1.0")
            .config("spark.scheduler.maxRegisteredResourcesWaitingTime", "600s")
        )
    else:
        builder = builder.master("local[*]")
    spark = builder.getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel("ERROR")
    # Spark remembers every step that led to a result, in case it has to redo it. Boosting
    # adds a step per tree, and after about 200 trees that list is too long for Java to send
    # out (StackOverflowError). With a checkpoint folder, Spark saves its progress every
    # 10 trees and starts a new list.
    sc.setCheckpointDir(f"{DATA_DIR}/checkpoints")

    # How many machines are we using? Two workers can share one, so we count the different
    # machine names. On the cluster the list also has the master node, where the driver (the
    # program handing out the work) runs, so we take one off.
    hosts = {e.host() for e in sc._jsc.sc().statusTracker().getExecutorInfos()}
    machines = len(hosts) - 1 if workers else 1
    print(f"Spark {spark.version}: {sc.defaultParallelism} cores on {machines} machine(s), "
          f"ready in {time.time() - start:.0f}s", flush=True)
    return spark


def register_views(spark, tables: list[str] | None = None) -> list[str]:
    """Open the warehouse tables as Spark SQL temp views; returns their names."""
    tables = tables or WAREHOUSE_TABLES
    for name in tables:
        spark.read.parquet(table_path(name)).createOrReplaceTempView(name)
    return tables
