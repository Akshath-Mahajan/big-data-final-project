-- Units and revenue per week: one GROUP BY over all 31.8M sales
SELECT FLOOR(DATEDIFF(t_dat, '2018-09-19') / 7) AS wk, COUNT(*) AS units, SUM(price) AS revenue
FROM hm_sales
GROUP BY FLOOR(DATEDIFF(t_dat, '2018-09-19') / 7);
