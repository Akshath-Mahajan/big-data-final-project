"""Time the queries in performance/queries/ with Spark, on the raw CSV and on our Parquet.

    python3 -m performance.query_performance <results.csv> <run number>
"""
import sys
import time
from pathlib import Path

from tools.config import CLEAN_DIR, RAW_FILES, get_spark
from preprocessing.preprocess import TX_SCHEMA

out, run = sys.argv[1], sys.argv[2]


def query(name):
    return Path(f"performance/queries/{name}.sql").read_text().strip().rstrip(";")


spark = get_spark("hm-queries")
spark.read.parquet(f"{CLEAN_DIR}/articles").createOrReplaceTempView("hm_articles")
csv = spark.read.csv(RAW_FILES["transactions"], header=True, schema=TX_SCHEMA)
sales = {
    # the CSV has no month folders and article_id is text, so both are worked out on the fly
    "csv": csv.selectExpr("t_dat", "customer_id", "CAST(article_id AS INT) AS article_id", "price",
                          "sales_channel_id", "date_format(t_dat, 'yyyy-MM') AS year_month"),
    "parquet": spark.read.parquet(f"{CLEAN_DIR}/transactions"),
}
spark.sql(query("warmup")).collect()  # not timed: the same warm-up query Hive gets

for fmt, df in sales.items():
    df.createOrReplaceTempView("hm_sales")
    for name in ["weekly", "types", "month"]:
        start = time.time()
        rows = spark.sql(query(name)).collect()
        seconds = time.time() - start
        print(f"{name} on {fmt}: {len(rows)} rows in {seconds:.1f}s")
        with open(out, "a") as f:
            f.write(f"{name},spark,{fmt},{run},{seconds:.2f}\n")
spark.stop()
