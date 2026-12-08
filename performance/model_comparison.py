"""Three steps towards a faster forecast.

    python3 -m performance.model_comparison baseline|at_once|coalesce <results.csv> <round>

The objective 5 notebook needs 4 models: 1 and 4 weeks ahead, for two test periods.
Each step changes one thing from the step before it:
  baseline   gradient-boosted trees (GBT), one model after another
  at_once    all 4 models at once
  coalesce   the training table in 4 partitions instead of 64
Boosting builds its trees one after another, because each tree corrects the one before. So
one model can't be split up, but whole models can be trained side by side.
All three use the same features and test weeks, and we record the time and the error.
"""
import sys
import time
from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import functions as F

from tools.config import REPORTS_DIR, get_spark, register_views

step, out, run = sys.argv[1], sys.argv[2], sys.argv[3]
spark = get_spark("hm-models")
register_views(spark, ["ptype_week"])
labels = pd.read_csv(REPORTS_DIR / "tables" / "obj4_season_labels.csv")
spark.createDataFrame(labels).createOrReplaceTempView("season_label")


def make_features(h):
    """One row per product type and week, using only what was known h weeks earlier."""
    return spark.sql(f"""
        SELECT p.product_type_name, l.season_label, p.wk, p.units, p.wk % 52 AS week_of_year,
               LOG1P(p.units) AS label,
               LOG1P(LAG(p.units, {h}) OVER w)     AS log_l1,
               LOG1P(LAG(p.units, {h + 1}) OVER w) AS log_l2,
               LOG1P(LAG(p.units, {h + 2}) OVER w) AS log_l3,
               LOG1P(LAG(p.units, {h + 3}) OVER w) AS log_l4,
               LAG(COALESCE(p.avg_discount, 0D), {h}) OVER w AS discount,
               LAG(COALESCE(p.online_share, 0D), {h}) OVER w AS online
        FROM ptype_week p JOIN season_label l ON l.product_type_name = p.product_type_name
        WINDOW w AS (PARTITION BY p.product_type_name ORDER BY p.wk)""")


FEATURES = [
    StringIndexer(inputCol="product_type_name", outputCol="type_idx"),
    StringIndexer(inputCol="season_label", outputCol="season_idx"),
    VectorAssembler(inputCols=["log_l1", "log_l2", "log_l3", "log_l4", "discount", "online",
                               "week_of_year", "type_idx", "season_idx"], outputCol="features")]
GBT = GBTRegressor(maxIter=200, maxDepth=5, stepSize=0.05, maxBins=64, seed=7)

STEPS = {  # step: (partitions, models trained at once)
    "baseline": (64, 1),
    "at_once": (64, 4),
    "coalesce": (4, 4),
}
partitions, at_once = STEPS[step]

# 64 is our normal setting, chosen for the sales table. This table has about 6,000 rows, so
# 64 partitions means many tiny tasks. 4 models x 4 partitions = 16 tasks, one for each core.
feats = {h: make_features(h).coalesce(partitions).cache() for h in (1, 4)}
for df in feats.values():
    df.count()  # build the features before the clock starts
jobs = [(h, lo, hi) for h in (1, 4) for lo, hi in [(52, 77), (78, 104)]]  # horizon, test weeks


def train_and_test(job):
    h, lo, hi = job
    model = Pipeline(stages=FEATURES + [GBT]).fit(feats[h].filter(F.col("wk").between(h + 4, lo - h - 1)))
    test = model.transform(feats[h].filter(F.col("wk").between(lo, hi)))
    return test.select("product_type_name", "units", "prediction").toPandas().assign(h=h)


start = time.time()
preds = pd.concat(ThreadPool(at_once).map(train_and_test, jobs, chunksize=1))
seconds = time.time() - start

preds = preds[preds.product_type_name != "Unknown"]
# error: total units the forecast is off by, as a share of the units sold
error = {h: (p.units - np.expm1(p.prediction)).abs().sum() / p.units.sum() for h, p in preds.groupby("h")}
print(f"{step}: {seconds:.0f}s with {feats[1].rdd.getNumPartitions()} partitions, "
      f"error {error[1]:.1%} one week ahead, {error[4]:.1%} four weeks ahead")
with open(out, "a") as f:
    f.write(f"{step},{run},{seconds:.1f},{error[1]:.4f},{error[4]:.4f}\n")
spark.stop()
