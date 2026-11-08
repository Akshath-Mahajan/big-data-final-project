"""Preprocessing: turn the three H&M CSV files into the tables the notebooks use.

    python -m preprocessing.preprocess          # about a minute on a laptop

It runs in three steps. Every table is built by one Spark SQL query, and the
queries appear below in the order they run. Every table is stored as Parquet
files in its own folder; there is no database, only these folders.

Step 1. Clean: data/raw/*.csv -> data/clean/                              step1_clean()
    1.1  Read the three CSVs, with the column types given up front        read_raw()
    1.2  Clean the sales: keep valid rows, make article_id a number,      CLEAN_TRANSACTIONS
         add year_month  -> data/clean/transactions/, a folder per month
    1.3  Clean the articles: keep the text labels                         CLEAN_ARTICLES
         -> data/clean/articles/
    1.4  Clean the customers: fill in blanks, add age bands               CLEAN_CUSTOMERS
         -> data/clean/customers/

Step 2. Warehouse: data/clean/ -> star schema in data/warehouse/          step2_warehouse()
    2.1  Open the three clean tables as SQL views                         load()
    2.2  dim_date: one row per day, with its week and season              DIM_DATE
    2.3  dim_article: one row per article, with its reference price       DIM_ARTICLE
    2.4  dim_customer: one row per customer, with a number key            DIM_CUSTOMER
    2.5  fact_sales: one row per unit sold, linked to the three           FACT_SALES
         dimensions by key  -> a folder per month

Step 3. Summaries: star schema -> 6 more tables in data/warehouse/        step3_summaries()
    3.1  Open fact_sales, dim_article and dim_date as SQL views           load()
    3.2  List every week and every month: the grid zeros go into          WEEKS, MONTHS
    3.3  Build ptype_week, article_week, dept_week, colour_month,         SUMMARIES
         ptype_month and daily_channel. Each is a separate table
         in its own folder; nothing is merged into the star schema.

Three decisions shape the whole pipeline:

  * No sale is dropped. The data has one row per unit sold and no quantity
    column, so two identical rows are one customer buying two of the same item.
  * Odd prices are flagged (is_price_outlier), not deleted. The unit was still
    sold, so it counts as demand; only price analysis leaves it out.
  * A table only keeps the columns the analysis uses.

To see the numbers behind what we say about the data, run
`python -m preprocessing.quality_report`.
"""

import time

from pyspark.sql import DataFrame, SparkSession

from tools.config import (
    CLEAN_DIR, FIRST_DATE, LAST_DATE, MAJOR_PTYPE_MIN_UNITS, PRICE_OUTLIER_HIGH,
    PRICE_OUTLIER_LOW, RAW_FILES, REF_PRICE_QUANTILE, WEEK_ORIGIN, get_spark,
    table_path, week_sql,
)


def save(df: DataFrame, path: str, by_month: bool = False, sort_by: list[str] | None = None):
    """Write a table as Parquet, replacing any old copy.

    Small tables go in a single file. Big ones (by_month=True) get one folder per
    year_month, so a query about one month only reads that month's folder.

    Spark splits a table into partitions: chunks of rows, each handled by one
    task, and each task writes its own file. The calls below decide how rows
    are grouped into partitions, and so how many files each table ends up with.
    """
    if by_month:
        # repartition: move all of a month's rows into the same partition, so each
        # month gets exactly one file. Without it, every task holding a few rows of
        # a month would write its own small file into that month's folder (up to
        # 64 per month for fact_sales, whose rows arrive spread out by customer).
        df = df.repartition("year_month")
        if sort_by:
            # sortWithinPartitions: sort the rows inside each partition (one month),
            # not across the whole table, which would need another shuffle.
            # Parquet stores the min and max of every column for each page of the
            # file by itself, and Spark skips pages whose range can't match a
            # filter. Sorted rows keep those ranges narrow, so skipping works.
            df = df.sortWithinPartitions(*sort_by)
        # partitionBy: one folder per month, named year_month=2019-06/. The month
        # is kept in the folder name, not inside the file.
        df.write.mode("overwrite").partitionBy("year_month").parquet(path)
    else:
        # coalesce(1): merge everything into one partition, so one file
        df.coalesce(1).write.mode("overwrite").parquet(path)
    print("  wrote", "/".join(path.split("/")[-2:]), flush=True)  # e.g. warehouse/fact_sales


def load(spark: SparkSession, path: str, name: str):
    """Read a Parquet table and give it a name that SQL queries can use.

    The name is a temporary view: it lasts only while this Spark session runs.
    Nothing is registered in a database; the table is just its folder of files.
    """
    spark.read.parquet(path).createOrReplaceTempView(name)


# =============================================================================
# Step 1: clean. Raw CSV -> data/clean/
# =============================================================================

# 1.1  Read the three CSVs
#
# Column types for two of the CSVs. Telling Spark the types up front means it
# doesn't read 3.5 GB first just to guess them. article_id is read as text
# because it has a leading zero ('0108775015'); the queries turn it into a number.
TX_SCHEMA = "t_dat DATE, customer_id STRING, article_id STRING, price DOUBLE, sales_channel_id INT"
CUSTOMERS_SCHEMA = ("customer_id STRING, FN DOUBLE, Active DOUBLE, club_member_status STRING, "
                    "fashion_news_frequency STRING, age INT, postal_code STRING")


def read_raw(spark: SparkSession) -> dict[str, DataFrame]:
    """The three CSV files as Spark DataFrames."""
    return {
        "transactions": spark.read.csv(RAW_FILES["transactions"], header=True,
                                       schema=TX_SCHEMA),
        # Every articles column we keep is text, so it is read without a schema.
        # detail_desc holds quoted text that can run over several lines: multiLine.
        "articles": spark.read.csv(RAW_FILES["articles"], header=True,
                                   multiLine=True, escape='"'),
        "customers": spark.read.csv(RAW_FILES["customers"], header=True,
                                    schema=CUSTOMERS_SCHEMA),
    }


# 1.2  data/clean/transactions
#
# One row per unit sold. The WHERE clause says what a valid sale is. On this data
# it drops nothing (quality_report.py counts it), but the rules are written down.
CLEAN_TRANSACTIONS = f"""
SELECT t_dat,
       customer_id,
       CAST(article_id AS INT)           AS article_id,        -- '0108775015' -> 108775015
       price,
       CAST(sales_channel_id AS TINYINT) AS sales_channel_id,  -- 1 = store, 2 = online
       date_format(t_dat, 'yyyy-MM')     AS year_month         -- used to split the files by month
FROM raw_transactions
WHERE t_dat BETWEEN DATE'{FIRST_DATE}' AND DATE'{LAST_DATE}'
  AND customer_id IS NOT NULL
  AND article_id IS NOT NULL
  AND price > 0
  AND sales_channel_id IN (1, 2)
"""

# 1.3  data/clean/articles
#
# One row per article. We keep the text labels and drop the numeric codes that
# repeat them (product_type_no, colour_group_code, ...). The labels are already
# tidy, except that two colour columns say 'undefined' where the rest say 'Unknown'.
CLEAN_ARTICLES = """
SELECT CAST(article_id AS INT) AS article_id,
       article_id              AS article_code,  -- the original text id, e.g. '0108775015'
       prod_name,
       product_type_name,
       product_group_name,
       graphical_appearance_name,
       colour_group_name,
       IF(lower(perceived_colour_value_name) = 'undefined', 'Unknown', perceived_colour_value_name)
           AS perceived_colour_value_name,
       IF(lower(perceived_colour_master_name) = 'undefined', 'Unknown', perceived_colour_master_name)
           AS perceived_colour_master_name,
       department_name,
       index_name,
       index_group_name,
       section_name,
       garment_group_name,
       detail_desc
FROM raw_articles
"""

# 1.4  data/clean/customers
#
# One row per customer. Blanks get a value that says what they mean, except age:
# a missing age stays missing, and its age band is 'Unknown'.
CLEAN_CUSTOMERS = """
SELECT customer_id,
       COALESCE(club_member_status, 'UNKNOWN')         AS club_member_status,      -- ACTIVE, PRE-CREATE, LEFT CLUB
       UPPER(COALESCE(fashion_news_frequency, 'NONE')) AS fashion_news_frequency,  -- NONE, REGULARLY, MONTHLY
       age,
       CASE WHEN age IS NULL THEN 'Unknown'
            WHEN age <= 24   THEN '16-24'  -- the youngest customer is 16
            WHEN age <= 34   THEN '25-34'
            WHEN age <= 44   THEN '35-44'
            WHEN age <= 54   THEN '45-54'
            WHEN age <= 64   THEN '55-64'
            ELSE '65+' END                             AS age_band
FROM raw_customers
"""


def step1_clean(spark: SparkSession):
    # 1.1 read the CSVs and name them raw_transactions, raw_articles, raw_customers
    for name, df in read_raw(spark).items():
        df.createOrReplaceTempView(f"raw_{name}")
    save(spark.sql(CLEAN_TRANSACTIONS), f"{CLEAN_DIR}/transactions", by_month=True)  # 1.2
    save(spark.sql(CLEAN_ARTICLES), f"{CLEAN_DIR}/articles")                         # 1.3
    save(spark.sql(CLEAN_CUSTOMERS), f"{CLEAN_DIR}/customers")                       # 1.4


# =============================================================================
# Step 2: warehouse. data/clean/ -> star schema in data/warehouse/
#
#                dim_date
#                    |  t_dat = date
#   dim_customer -- fact_sales -- dim_article
#     customer_sk        |          article_id
#
# The "warehouse" is just the folder data/warehouse/: one folder of Parquet
# files per table, with no database or warehouse software behind it. The star
# is in the keys: fact_sales carries t_dat, customer_sk and article_id, which
# match each dimension's key. Parquet can't enforce links between tables, so
# the joins below rely on them, and quality_report.py checks that every
# sale still finds its article and customer.
# =============================================================================

# 2.2  dim_date
#
# One row per day of data (734 days). Weeks run Wednesday to Tuesday, counted
# from Wednesday 19 Sep 2018, the day before the data starts, so the data covers
# weeks 0 to 104. A season-year is 52 weeks, so week w and week w - 52 are the
# same week one year apart.
DIM_DATE = f"""
WITH days AS (                                       -- one row per day
    SELECT explode(sequence(DATE'{FIRST_DATE}', DATE'{LAST_DATE}', INTERVAL 1 DAY)) AS date
),
days_with_week AS (
    SELECT date, {week_sql('date')} AS wk FROM days   -- floor(days since 19 Sep 2018 / 7)
)
SELECT date,
       wk,
       date_add(DATE'{WEEK_ORIGIN}', wk * 7) AS week_start,   -- the Wednesday the week starts on
       year(date)                            AS year,
       month(date)                           AS month,
       date_format(date, 'yyyy-MM')          AS year_month,
       CASE WHEN month(date) IN (12, 1, 2) THEN 'Winter'
            WHEN month(date) IN (3, 4, 5)  THEN 'Spring'
            WHEN month(date) IN (6, 7, 8)  THEN 'Summer'
            ELSE 'Autumn' END                AS season,
       CASE WHEN wk <= 51  THEN 'Y1'
            WHEN wk <= 103 THEN 'Y2'
            ELSE 'Y3' END                    AS season_year,
       -- Sep 2018 and Sep 2020 are partial months, so monthly totals are divided by this
       CAST(COUNT(*) OVER (PARTITION BY year(date), month(date)) AS INT) AS days_in_month_data
FROM days_with_week
ORDER BY date
"""

# 2.3  dim_article
#
# One row per article: its clean labels plus facts about its sales.
#   ref_price       the article's full price, taken as its 95th-percentile sale price.
#                   Prices are scaled by H&M, so a price is only ever compared with
#                   its own article's ref_price.
#   is_major_ptype  the article's product type sold 30,000+ units in total. Those
#                   58 types are big enough for seasonality and forecasting.
DIM_ARTICLE = f"""
WITH article_sales AS (                              -- one row per article that sold
    SELECT article_id,
           percentile_approx(price, {REF_PRICE_QUANTILE}) AS ref_price,
           COUNT(*)                         AS total_units,
           MIN({week_sql('t_dat')})          AS first_wk,
           MAX({week_sql('t_dat')})          AS last_wk
    FROM transactions
    GROUP BY article_id
),
type_sales AS (                                      -- one row per product type
    SELECT a.product_type_name, SUM(s.total_units) AS units
    FROM articles a JOIN article_sales s ON a.article_id = s.article_id
    GROUP BY a.product_type_name
)
SELECT a.*,
       s.ref_price,
       COALESCE(s.total_units, 0)                      AS total_units,
       s.first_wk,
       s.last_wk,
       COALESCE(s.total_units, 0) > 0                  AS has_sales,
       COALESCE(t.units, 0) >= {MAJOR_PTYPE_MIN_UNITS} AS is_major_ptype
FROM articles a
LEFT JOIN article_sales s ON a.article_id = s.article_id       -- LEFT: keep articles that never sold
LEFT JOIN type_sales t    ON a.product_type_name = t.product_type_name
"""

# 2.4  dim_customer
#
# One row per customer. customer_id is a 64-character text hash, so fact_sales
# uses customer_sk instead: a whole number (1, 2, 3, ...) given to each customer
# in customer_id order. That makes the 31.8M-row fact table about 3x smaller.
DIM_CUSTOMER = """
WITH customer_sales AS (
    SELECT customer_id, COUNT(*) AS total_units
    FROM transactions
    GROUP BY customer_id
)
SELECT CAST(ROW_NUMBER() OVER (ORDER BY c.customer_id) AS INT) AS customer_sk,
       c.*,
       COALESCE(s.total_units, 0) AS total_units
FROM customers c
LEFT JOIN customer_sales s ON c.customer_id = s.customer_id
"""

# 2.5  fact_sales
#
# One row per unit sold (31.8M rows), linked to the dimensions by their keys.
#   discount          1 - price / ref_price, but never below 0: a sale above
#                     the reference price counts as 0% off.
#   is_price_outlier  price below 10% or above 150% of ref_price. Most likely a
#                     data error, so price analysis leaves these rows out.
# The BROADCAST hint: dim_article is small, so Spark sends a copy to every task
# rather than shuffling all 31.8M sales across the cluster to do the join.
FACT_SALES = f"""
SELECT /*+ BROADCAST(a) */
       t.t_dat,
       {week_sql('t.t_dat')}                            AS wk,
       c.customer_sk,
       t.article_id,
       t.price,
       t.sales_channel_id,
       CAST(t.sales_channel_id = 2 AS TINYINT)          AS is_online,  -- so AVG(is_online) = online share
       a.ref_price,
       GREATEST(0, 1 - t.price / a.ref_price)           AS discount,
       (t.price < {PRICE_OUTLIER_LOW} * a.ref_price
        OR t.price > {PRICE_OUTLIER_HIGH} * a.ref_price)  AS is_price_outlier,
       t.year_month
FROM transactions t
JOIN dim_article  a ON t.article_id  = a.article_id
JOIN dim_customer c ON t.customer_id = c.customer_id
"""


def step2_warehouse(spark: SparkSession):
    # 2.1 open the clean tables as SQL views named transactions, articles, customers
    for name in ["transactions", "articles", "customers"]:
        load(spark, f"{CLEAN_DIR}/{name}", name)
    # 2.2-2.4 build each dimension, save it, then open the saved copy as a view:
    # fact_sales is built from the saved dimensions
    for name, sql in [("dim_date", DIM_DATE),           # 2.2
                      ("dim_article", DIM_ARTICLE),     # 2.3
                      ("dim_customer", DIM_CUSTOMER)]:  # 2.4
        save(spark.sql(sql), table_path(name))
        load(spark, table_path(name), name)
    # 2.5 fact_sales, sorted by article within each month, so a query about a few
    # articles can skip most of each file
    save(spark.sql(FACT_SALES), table_path("fact_sales"), by_month=True,
         sort_by=["article_id", "t_dat"])


# =============================================================================
# Step 3: summaries. fact_sales + dimensions -> small tables in data/warehouse/
#
# These are the totals every notebook needs, computed once from the 31.8M sales.
#
# Most of them are "dense": they have a row for every product type (or
# department, colour, day) in every week (or month), with 0 units where nothing
# sold. A missing row would quietly break week-on-week and year-on-year
# comparisons. Every dense query works the same way:
#   1. sales: add up the sales that happened                  GROUP BY
#   2. grid:  list every type x every week                    CROSS JOIN
#   3. put the sales on the grid, with 0 where there are none LEFT JOIN + COALESCE
#
# Price measures (avg_discount, units_disc20) leave out is_price_outlier rows,
# and units_priced counts the rows they use. Units and revenue count every row.
# =============================================================================

# 3.2  The grid: every week and every month, so a missing sale can be filled in as 0
WEEKS = "SELECT DISTINCT wk, week_start FROM dim_date"                           # 105 weeks
MONTHS = "SELECT DISTINCT year_month, year, month, days_in_month_data FROM dim_date"  # 25 months

# 3.3  The six summary tables. Each is saved as its own table in data/warehouse/;
#      nothing is merged into the star-schema tables.
SUMMARIES = {
    # product type x week, dense
    "ptype_week": """
        WITH sales AS (
            SELECT a.product_type_name, f.wk,
                   COUNT(*)                                       AS units,
                   SUM(f.price)                                   AS revenue,
                   COUNT(*) FILTER (WHERE NOT f.is_price_outlier) AS units_priced,
                   AVG(f.discount) FILTER (WHERE NOT f.is_price_outlier) AS avg_discount,
                   COUNT(*) FILTER (WHERE NOT f.is_price_outlier AND f.discount >= 0.2)
                                                                  AS units_disc20,  -- 20%+ off
                   AVG(f.is_online)                               AS online_share
            FROM fact_sales f JOIN dim_article a ON f.article_id = a.article_id
            GROUP BY a.product_type_name, f.wk
        ),
        types AS (SELECT DISTINCT product_type_name, is_major_ptype FROM dim_article WHERE has_sales)
        SELECT t.product_type_name, w.wk, w.week_start, t.is_major_ptype,
               COALESCE(s.units, 0)        AS units,
               COALESCE(s.revenue, 0)      AS revenue,
               COALESCE(s.units_priced, 0) AS units_priced,
               s.avg_discount,                            -- empty in a week with no sales
               COALESCE(s.units_disc20, 0) AS units_disc20,
               s.online_share
        FROM types t CROSS JOIN weeks w
        LEFT JOIN sales s ON s.product_type_name = t.product_type_name AND s.wk = w.wk
    """,

    # article x week. Not dense: most articles sell in only some weeks, and a full
    # grid would be 11M rows of mostly zeros. A missing week means 0 units.
    "article_week": """
        SELECT article_id, wk,
               COUNT(*)                                     AS units,
               SUM(price)                                   AS revenue,
               AVG(discount) FILTER (WHERE NOT is_price_outlier) AS avg_discount,
               AVG(is_online)                               AS online_share
        FROM fact_sales
        GROUP BY article_id, wk
    """,

    # department x week, dense
    "dept_week": """
        WITH sales AS (
            SELECT a.department_name, f.wk,
                   COUNT(*) AS units, SUM(f.price) AS revenue, AVG(f.is_online) AS online_share
            FROM fact_sales f JOIN dim_article a ON f.article_id = a.article_id
            GROUP BY a.department_name, f.wk
        ),
        depts AS (SELECT DISTINCT department_name FROM dim_article WHERE has_sales)
        SELECT d.department_name, w.wk, w.week_start,
               COALESCE(s.units, 0)   AS units,
               COALESCE(s.revenue, 0) AS revenue,
               s.online_share
        FROM depts d CROSS JOIN weeks w
        LEFT JOIN sales s ON s.department_name = d.department_name AND s.wk = w.wk
    """,

    # colour x calendar month, dense
    "colour_month": """
        WITH sales AS (
            SELECT a.colour_group_name, f.year_month, COUNT(*) AS units, SUM(f.price) AS revenue
            FROM fact_sales f JOIN dim_article a ON f.article_id = a.article_id
            GROUP BY a.colour_group_name, f.year_month
        ),
        colours AS (SELECT DISTINCT colour_group_name FROM dim_article WHERE has_sales)
        SELECT c.colour_group_name, m.year_month, m.year, m.month, m.days_in_month_data,
               COALESCE(s.units, 0)                        AS units,
               COALESCE(s.revenue, 0)                      AS revenue,
               COALESCE(s.units, 0) / m.days_in_month_data AS units_per_day
        FROM colours c CROSS JOIN months m
        LEFT JOIN sales s ON s.colour_group_name = c.colour_group_name AND s.year_month = m.year_month
    """,

    # product type x calendar month, dense
    "ptype_month": """
        WITH sales AS (
            SELECT a.product_type_name, f.year_month,
                   COUNT(*) AS units, SUM(f.price) AS revenue,
                   AVG(f.discount) FILTER (WHERE NOT f.is_price_outlier) AS avg_discount
            FROM fact_sales f JOIN dim_article a ON f.article_id = a.article_id
            GROUP BY a.product_type_name, f.year_month
        ),
        types AS (SELECT DISTINCT product_type_name, is_major_ptype FROM dim_article WHERE has_sales)
        SELECT t.product_type_name, t.is_major_ptype, m.year_month, m.year, m.month,
               m.days_in_month_data,
               COALESCE(s.units, 0)                        AS units,
               COALESCE(s.revenue, 0)                      AS revenue,
               s.avg_discount,
               COALESCE(s.units, 0) / m.days_in_month_data AS units_per_day
        FROM types t CROSS JOIN months m
        LEFT JOIN sales s ON s.product_type_name = t.product_type_name AND s.year_month = m.year_month
    """,

    # day x sales channel, dense
    "daily_channel": """
        WITH sales AS (
            SELECT t_dat, sales_channel_id, COUNT(*) AS units, SUM(price) AS revenue
            FROM fact_sales
            GROUP BY t_dat, sales_channel_id
        ),
        channels AS (SELECT * FROM VALUES (1, 'store'), (2, 'online') AS c(sales_channel_id, channel))
        SELECT d.date AS t_dat, d.wk, d.year_month, c.sales_channel_id, c.channel,
               COALESCE(s.units, 0)   AS units,
               COALESCE(s.revenue, 0) AS revenue
        FROM dim_date d CROSS JOIN channels c
        LEFT JOIN sales s ON s.t_dat = d.date AND s.sales_channel_id = c.sales_channel_id
    """,
}


def step3_summaries(spark: SparkSession):
    # 3.1 open the star-schema tables the summaries are built from
    for name in ["dim_date", "dim_article", "fact_sales"]:
        load(spark, table_path(name), name)
    # 3.2 the grid: every week and every month
    spark.sql(WEEKS).createOrReplaceTempView("weeks")
    spark.sql(MONTHS).createOrReplaceTempView("months")
    # 3.3 build each summary table and save it as its own folder in data/warehouse/
    for name, sql in SUMMARIES.items():
        save(spark.sql(sql), table_path(name))


# =============================================================================
def main():
    spark = get_spark("hm-preprocess")
    start = time.time()
    for title, step in [("Step 1: clean", step1_clean),
                        ("Step 2: warehouse", step2_warehouse),
                        ("Step 3: summaries", step3_summaries)]:
        print(f"[{time.time() - start:5.0f}s] {title}", flush=True)
        step(spark)
    print(f"[{time.time() - start:5.0f}s] done", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
