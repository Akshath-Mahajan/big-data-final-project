-- Not timed: a small query that makes the engine start up
SELECT COUNT(DISTINCT product_type_name) AS types FROM hm_articles;
