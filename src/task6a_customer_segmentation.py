"""
TASK 6 (approach 1) - Customer segmentation with RFM features and K-means.

  Recency   = days since the customer's last purchase
  Frequency = number of orders
  Monetary  = total amount spent (UGX)

K-means (Spark MLlib) groups customers with similar RFM profiles. The number
of clusters k is chosen with the silhouette score.

Run:  python src/task6a_customer_segmentation.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pyspark.ml.clustering import KMeans  # noqa: E402
from pyspark.ml.evaluation import ClusteringEvaluator  # noqa: E402
from pyspark.ml.feature import StandardScaler, VectorAssembler  # noqa: E402

from common import (CHART_DIR, F, banner, clean_transactions, get_spark,  # noqa: E402
                    load_transactions, save_table)

spark = get_spark("Task6a_Segmentation")
tx = clean_transactions(load_transactions(spark))
REFERENCE_DATE = "2026-12-01"   # the day after the last transaction

banner("Build RFM features for every customer")
rfm = (tx.groupBy("customer_id")
       .agg(F.datediff(F.lit(REFERENCE_DATE), F.max("order_date")).alias("recency_days"),
            F.countDistinct("order_id").alias("frequency"),
            F.round(F.sum("revenue"), 0).alias("monetary_UGX"))
       .withColumn("log_monetary", F.log1p("monetary_UGX"))
       .withColumn("log_frequency", F.log1p("frequency")))
rfm.orderBy(F.desc("monetary_UGX")).show(5)
print(f"Customers with at least one purchase: {rfm.count():,}")

assembler = VectorAssembler(inputCols=["recency_days", "log_frequency", "log_monetary"], outputCol="raw")
scaler = StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True)
data = assembler.transform(rfm)
data = scaler.fit(data).transform(data).cache()

banner("Choose k with the silhouette score (higher = better separated clusters)")
evaluator = ClusteringEvaluator(featuresCol="features")
scores = []
for k in range(2, 8):
    model = KMeans(k=k, seed=42, featuresCol="features").fit(data)
    s = evaluator.evaluate(model.transform(data))
    scores.append((k, s))
    print(f"k = {k}: silhouette = {s:.3f}")
# business needs at least 4 groups to act on; pick the best k among 4..7
best_k = max((ks for ks in scores if ks[0] >= 4), key=lambda ks: ks[1])[0]
print(f"Chosen k = {best_k}")

model = KMeans(k=best_k, seed=42, featuresCol="features").fit(data)
seg = model.transform(data)

banner("Segment profiles")
profile = (seg.groupBy("prediction")
           .agg(F.count("*").alias("customers"),
                F.round(F.avg("recency_days"), 0).alias("avg_recency_days"),
                F.round(F.avg("frequency"), 1).alias("avg_orders"),
                F.round(F.avg("monetary_UGX") / 1e3, 0).alias("avg_spend_UGX_k"),
                F.round(F.sum("monetary_UGX") / 1e6, 1).alias("total_spend_UGX_m"))
           .orderBy(F.desc("avg_spend_UGX_k")))
pdf = profile.toPandas()


def name_segment(row, all_rows):
    """Give each cluster a business name from its RFM profile."""
    if row["avg_spend_UGX_k"] == all_rows["avg_spend_UGX_k"].max():
        return "Champions (VIP)"
    if row["avg_recency_days"] == all_rows["avg_recency_days"].max():
        return "Lost / churned"
    if row["avg_orders"] >= all_rows["avg_orders"].median():
        return "Loyal regulars"
    return "Occasional / new"


pdf["segment_name"] = [name_segment(r, pdf) for _, r in pdf.iterrows()]
total_spend = pdf["total_spend_UGX_m"].sum()
pdf["share_of_revenue_pct"] = (100 * pdf["total_spend_UGX_m"] / total_spend).round(1)
pdf["share_of_customers_pct"] = (100 * pdf["customers"] / pdf["customers"].sum()).round(1)
print(pdf.to_string(index=False))
pdf.to_csv(os.path.join(os.path.dirname(CHART_DIR), "tables", "task6a_segments.csv"), index=False)

names = dict(zip(pdf["prediction"], pdf["segment_name"]))
mapping = F.create_map(*[x for k, v in names.items() for x in (F.lit(int(k)), F.lit(v))])
labelled = seg.withColumn("segment_name", mapping[F.col("prediction")])
print("\nExample customers in each segment:")
labelled.select("customer_id", "recency_days", "frequency", "monetary_UGX", "segment_name") \
        .orderBy(F.rand(seed=1)).show(8)
save_table(labelled.select("customer_id", "recency_days", "frequency", "monetary_UGX",
                           "segment_name"), "task6a_customer_segments_full")

# chart: recency vs spend coloured by segment
sample = labelled.select("recency_days", "monetary_UGX", "segment_name").toPandas()
fig, ax = plt.subplots(figsize=(9, 5.5))
for name, grp in sample.groupby("segment_name"):
    ax.scatter(grp["recency_days"], grp["monetary_UGX"] / 1e6, s=8, alpha=0.6, label=name)
ax.set_yscale("log")
ax.set_xlabel("Recency (days since last purchase)")
ax.set_ylabel("Total spend (UGX million, log scale)")
ax.set_title(f"Customer segments from K-means on RFM features (k = {best_k})")
ax.legend(markerscale=3)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "task6a_segments.png"), dpi=150)
print("Chart saved: outputs/charts/task6a_segments.png")
spark.stop()
