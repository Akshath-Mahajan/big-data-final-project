"""Count the things we say about the data in the report and slides.

    python -m preprocessing.quality_report      # after preprocessing
"""

from pathlib import Path

import pyarrow.parquet as pq

from tools.config import (
    CLEAN_DIR, PRICE_OUTLIER_HIGH, PRICE_OUTLIER_LOW, RAW_FILES, WAREHOUSE_DIR,
    get_spark, register_views, table_path,
)
from preprocessing.preprocess import load, read_raw


def parquet_files(folder):
    return list(Path(folder).rglob("*.parquet"))


def folder_mb(folder):
    """Size on disk of all the Parquet files in a folder."""
    return sum(f.stat().st_size for f in parquet_files(folder)) / 1e6


def column_mb(folder, column):
    """Size on disk of one column. Parquet notes the size of every column in each file."""
    total = 0
    for f in parquet_files(folder):
        meta = pq.ParquetFile(f).metadata
        position = meta.schema.names.index(column)
        total += sum(meta.row_group(i).column(position).total_compressed_size for i in range(meta.num_row_groups))
    return total / 1e6


def main():
    spark = get_spark("hm-quality-report")
    for name, df in read_raw(spark).items():
        df.createOrReplaceTempView(f"raw_{name}")
    load(spark, f"{CLEAN_DIR}/transactions", "clean_transactions")
    register_views(spark, ["fact_sales"])

    # The raw files
    rows = {name: spark.sql(f"SELECT COUNT(*) FROM raw_{name}").first()[0] for name in RAW_FILES}
    raw_mb = {name: Path(path).stat().st_size / 1e6 for name, path in RAW_FILES.items()}

    raw = spark.sql("""
        SELECT MIN(t_dat) AS first_day, MAX(t_dat) AS last_day, COUNT(DISTINCT t_dat) AS days,
               COUNT_IF(t_dat IS NULL OR customer_id IS NULL OR article_id IS NULL
                        OR price IS NULL OR sales_channel_id IS NULL) AS with_blanks
        FROM raw_transactions""").first()
    different = spark.sql("SELECT COUNT(*) FROM (SELECT DISTINCT * FROM raw_transactions)").first()[0]
    repeats = rows["transactions"] - different

    # After preprocessing. fact_sales only has the sales that found their article and customer.
    clean = spark.sql("SELECT COUNT(*) FROM clean_transactions").first()[0]
    fact = spark.sql("SELECT COUNT(*) AS rows, COUNT_IF(is_price_outlier) AS odd_prices FROM fact_sales").first()
    clean_sales, fact_sales = f"{CLEAN_DIR}/transactions", table_path("fact_sales")

    print("\nThe raw files")
    for name in RAW_FILES:
        print(f"  {name}: {rows[name]:,} rows, {raw_mb[name]:,.0f} MB")
    print(f"  sales from {raw.first_day} to {raw.last_day}, on {raw.days} of "
          f"{(raw.last_day - raw.first_day).days + 1} days")
    print(f"  sales with a missing value: {raw.with_blanks:,}")
    print(f"  rows that repeat another row: {repeats:,} ({repeats / rows['transactions']:.1%})")

    print("\nAfter preprocessing")
    print(f"  sales dropped by the cleaning checks: {rows['transactions'] - clean:,}")
    print(f"  sales without a matching article or customer: {clean - fact.rows:,}")
    print(f"  sales at the end: {fact.rows:,}")
    print(f"  unusual prices (below {PRICE_OUTLIER_LOW:.0%} or above {PRICE_OUTLIER_HIGH:.0%} of the full price): "
          f"{fact.odd_prices:,} ({fact.odd_prices / fact.rows:.2%})")

    print("\nSizes")
    print(f"  all the data: {sum(raw_mb.values()):,.0f} MB raw, {folder_mb(CLEAN_DIR):,.0f} MB clean, "
          f"{folder_mb(WAREHOUSE_DIR):,.0f} MB finished")
    print(f"  sales table: {folder_mb(clean_sales):,.0f} MB clean, {folder_mb(fact_sales):,.0f} MB finished")
    print(f"  customer column: {column_mb(clean_sales, 'customer_id'):,.0f} MB as text, "
          f"{column_mb(fact_sales, 'customer_sk'):,.0f} MB as a number")
    spark.stop()


if __name__ == "__main__":
    main()
