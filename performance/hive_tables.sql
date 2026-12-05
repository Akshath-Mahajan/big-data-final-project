-- Point Hive at the Parquet files that preprocessing wrote. EXTERNAL: Hive only
-- reads them, so dropping a table doesn't delete any data.
DROP TABLE IF EXISTS hm_sales;
CREATE EXTERNAL TABLE hm_sales (
    t_dat DATE, customer_id STRING, article_id INT, price DOUBLE, sales_channel_id TINYINT)
PARTITIONED BY (year_month STRING)
STORED AS PARQUET
LOCATION '${hivevar:data}/clean/transactions';
MSCK REPAIR TABLE hm_sales;

DROP TABLE IF EXISTS hm_articles;
CREATE EXTERNAL TABLE hm_articles (article_id INT, product_type_name STRING)
STORED AS PARQUET
LOCATION '${hivevar:data}/clean/articles';
