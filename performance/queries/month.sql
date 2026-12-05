-- One month by channel: with a folder per month, only that folder is read
SELECT sales_channel_id, COUNT(*) AS units
FROM hm_sales
WHERE year_month = '2019-06'
GROUP BY sales_channel_id;
