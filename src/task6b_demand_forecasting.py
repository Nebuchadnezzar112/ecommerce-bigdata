"""
TASK 6 (approach 2) - Sales / demand forecasting with Gradient-Boosted Trees.

Predicts the number of units each product category will sell per day, using
features built with Spark window functions:
  lag features (sales 1, 7 and 14 days before), 7- and 28-day rolling averages,
  day of week, month, December and Black Friday calendar flags and the category.

The model is trained on Jan 2025 - Sep 2026 and tested on Oct - Nov 2026 (a
time-based split: the model never sees the future). It is compared with a
simple baseline that predicts "the same as the average of the last 7 days".

Run:  python src/task6b_demand_forecasting.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pyspark.ml import Pipeline  # noqa: E402
from pyspark.ml.evaluation import RegressionEvaluator  # noqa: E402
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler  # noqa: E402
from pyspark.ml.regression import GBTRegressor  # noqa: E402
from pyspark.sql.window import Window  # noqa: E402

from common import (CHART_DIR, F, banner, clean_transactions, get_spark,  # noqa: E402
                    load_transactions, save_table)

spark = get_spark("Task6b_Forecasting")
tx = clean_transactions(load_transactions(spark))

banner("Daily units sold per category (filling days with no sales with 0)")
daily = tx.groupBy("category", "order_date").agg(F.sum("quantity").alias("units"))
dates = spark.sql("SELECT explode(sequence(to_date('2025-01-01'), to_date('2026-11-30'), "
                  "interval 1 day)) AS order_date")
cats = tx.select("category").distinct()
grid = cats.crossJoin(dates)
daily = (grid.join(daily, ["category", "order_date"], "left")
         .fillna(0, subset=["units"]))
print(f"Rows (7 categories x 699 days): {daily.count():,}")

banner("Feature engineering with window functions")
w = Window.partitionBy("category").orderBy("order_date")
feat = (daily
        .withColumn("lag_1", F.lag("units", 1).over(w))
        .withColumn("lag_7", F.lag("units", 7).over(w))
        .withColumn("lag_14", F.lag("units", 14).over(w))
        .withColumn("avg_7", F.avg("units").over(w.rowsBetween(-7, -1)))
        .withColumn("avg_28", F.avg("units").over(w.rowsBetween(-28, -1)))
        .withColumn("day_of_week", F.dayofweek("order_date"))
        .withColumn("month", F.month("order_date"))
        .withColumn("december", (F.month("order_date") == 12).cast("int"))
        # Black Friday weekend = last Friday of November + Sat + Sun (a known calendar event)
        .withColumn("black_friday",
                    ((F.month("order_date") == 11) &
                     (((F.dayofweek("order_date") == 6) & (F.dayofmonth("order_date") >= 24)) |
                      ((F.dayofweek("order_date") == 7) & (F.dayofmonth("order_date") >= 25)) |
                      ((F.dayofweek("order_date") == 1) & (F.dayofmonth("order_date") >= 26)))).cast("int"))
        .dropna()
        # Trees cannot extrapolate a growing trend, so the model learns the RATIO of
        # today's sales to the 28-day average; the forecast is ratio x 28-day average.
        .filter(F.col("avg_28") > 0)
        .withColumn("ratio_target", F.col("units") / F.col("avg_28"))
        .withColumn("lag_1_rel", F.col("lag_1") / F.col("avg_28"))
        .withColumn("lag_7_rel", F.col("lag_7") / F.col("avg_28"))
        .withColumn("lag_14_rel", F.col("lag_14") / F.col("avg_28"))
        .withColumn("avg_7_rel", F.col("avg_7") / F.col("avg_28")))
feat.select("category", "order_date", "units", "lag_1", "lag_7", "avg_7", "avg_28",
            "day_of_week", "black_friday").orderBy(F.desc("order_date")).show(5)

train = feat.filter(F.col("order_date") < "2026-10-01")
test = feat.filter(F.col("order_date") >= "2026-10-01")
print(f"Training rows: {train.count():,}   Test rows (Oct-Nov 2026): {test.count():,}")

pipeline = Pipeline(stages=[
    StringIndexer(inputCol="category", outputCol="cat_idx"),
    OneHotEncoder(inputCols=["cat_idx"], outputCols=["cat_vec"]),
    VectorAssembler(inputCols=["lag_1_rel", "lag_7_rel", "lag_14_rel", "avg_7_rel", "day_of_week",
                               "month", "december", "black_friday", "cat_vec"], outputCol="features"),
    GBTRegressor(featuresCol="features", labelCol="ratio_target", maxIter=60, maxDepth=4, seed=42),
])

banner("Train the Gradient-Boosted Trees model")
model = pipeline.fit(train)
pred = (model.transform(test)
        .withColumn("prediction", F.greatest(F.lit(0.0), F.col("prediction") * F.col("avg_28")))
        .withColumn("baseline", F.col("avg_7")))


def metrics(col):
    rmse = RegressionEvaluator(labelCol="units", predictionCol=col, metricName="rmse").evaluate(pred)
    mae = RegressionEvaluator(labelCol="units", predictionCol=col, metricName="mae").evaluate(pred)
    wape = pred.agg((F.sum(F.abs(F.col("units") - F.col(col))) / F.sum("units")).alias("w")).collect()[0]["w"]
    return rmse, mae, 100 * wape


banner("Test results, Oct - Nov 2026 (lower is better)")
rows = []
for label, col in [("Baseline: average of last 7 days", "baseline"), ("GBT model", "prediction")]:
    rmse, mae, wape = metrics(col)
    rows.append((label, round(rmse, 2), round(mae, 2), round(wape, 1)))
    print(f"{label:<34} RMSE = {rmse:6.2f}   MAE = {mae:6.2f}   WAPE = {wape:5.1f}%")
save_table(spark.createDataFrame(rows, ["model", "RMSE", "MAE", "WAPE_pct"]), "task6b_forecast_metrics")

gbt = model.stages[-1]
names = ["lag_1_rel", "lag_7_rel", "lag_14_rel", "avg_7_rel", "day_of_week", "month", "december",
         "black_friday"]
imp = sorted(zip(names, gbt.featureImportances.toArray()[:len(names)]), key=lambda x: -x[1])
print("\nMost important features:")
for n, v in imp[:5]:
    print(f"  {n:<14}{v:.3f}")

banner("Forecast vs actual, total units per day, last 4 weeks of the test period")
total = (pred.groupBy("order_date")
         .agg(F.sum("units").alias("actual_units"),
              F.round(F.sum("prediction"), 0).alias("forecast_units"),
              F.round(F.sum("baseline"), 0).alias("baseline_units"))
         .orderBy("order_date"))
total.filter(F.col("order_date") >= "2026-11-03").show(28)
pdf = save_table(total, "task6b_forecast_vs_actual")

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(pdf["order_date"], pdf["actual_units"], label="Actual", color="#222222", lw=1.6)
ax.plot(pdf["order_date"], pdf["forecast_units"], label="GBT forecast", color="#2f6db5", lw=1.6)
ax.plot(pdf["order_date"], pdf["baseline_units"], label="7-day average baseline",
        color="#c0504d", lw=1.2, ls="--")
ax.set_ylabel("Units sold per day (all categories)")
ax.set_title("Daily demand forecast vs actual, Oct - Nov 2026 (test period)")
ax.legend()
ax.tick_params(axis="x", rotation=45)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "task6b_forecast.png"), dpi=150)
print("Chart saved: outputs/charts/task6b_forecast.png")
spark.stop()
