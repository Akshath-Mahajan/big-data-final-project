"""Can it read a file bigger than its memory? The same job in pandas, Dask and Spark.

    python performance/memory_limit.py pandas|dask|spark <transactions_train.csv>

The job: read the 3.5 GB sales CSV and count the units sold each day.
On Dataproc's master node every user is limited to 3 GB of memory, and a program
that goes over it is killed. Dask and Spark get 2 cores; pandas always uses one.
"""
import sys
import time

tool, path = sys.argv[1], sys.argv[2]
types = {"customer_id": "str", "article_id": "str", "price": "float64", "sales_channel_id": "int64"}
start = time.time()

if tool == "pandas":
    # loads the whole file, then counts
    import pandas as pd
    units = pd.read_csv(path, dtype=types, parse_dates=["t_dat"]).groupby("t_dat").size()

elif tool == "dask":
    # reads the file in pieces, 2 at a time
    import dask
    import dask.dataframe as dd
    dask.config.set(scheduler="threads", num_workers=2)
    units = dd.read_csv(path, dtype=types, parse_dates=["t_dat"], blocksize="64MB").groupby("t_dat").size().compute()

elif tool == "spark":
    # reads the file in pieces, 2 at a time
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master("local[2]")
             .config("spark.submit.deployMode", "client")
             .config("spark.driver.memory", "1500m").getOrCreate())
    sales = spark.read.csv(f"file://{path}", header=True, schema="t_dat DATE, customer_id STRING, "
                           "article_id STRING, price DOUBLE, sales_channel_id INT")
    units = sales.groupBy("t_dat").count().toPandas()["count"]

print(f"{tool}: {units.sum():,} units over {len(units)} days in {time.time() - start:.0f}s")
