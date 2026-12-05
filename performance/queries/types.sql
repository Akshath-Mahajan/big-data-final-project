-- Best-selling product types: a join, then a GROUP BY, then a sort
SELECT a.product_type_name, COUNT(*) AS units
FROM hm_sales s
JOIN hm_articles a ON s.article_id = a.article_id
GROUP BY a.product_type_name
ORDER BY units DESC;
