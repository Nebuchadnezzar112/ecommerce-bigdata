"""
TASK 6 (approach 3) - Product recommendation with ALS collaborative filtering.

Uses implicit feedback (how many units each customer bought of each product)
to learn hidden customer and product "taste" factors with Alternating Least
Squares (ALS). Evaluation is time-based:
  train = purchases up to 31 Aug 2026
  test  = what the same customers bought from 1 Sep 2026
For each test customer we recommend 10 products and measure how many of the
products they really bought appear in the list, compared with simply
recommending the 10 best sellers to everyone.

Run:  python src/task6c_recommendations.py
"""

from pyspark.ml.evaluation import RankingEvaluator
from pyspark.ml.feature import StringIndexer
from pyspark.ml.recommendation import ALS

from common import (F, banner, clean_transactions, get_spark, load_products,
                    load_transactions, save_table)

spark = get_spark("Task6c_Recommendations")
tx = clean_transactions(load_transactions(spark))
products = load_products(spark)

indexer_c = StringIndexer(inputCol="customer_id", outputCol="user").fit(tx)
indexer_p = StringIndexer(inputCol="product_id", outputCol="item").fit(tx)
tx = indexer_p.transform(indexer_c.transform(tx))

CUTOFF = "2026-09-01"
train_tx = tx.filter(F.col("order_date") < CUTOFF)
test_tx = tx.filter(F.col("order_date") >= CUTOFF)

train = train_tx.groupBy("user", "item").agg(F.sum("quantity").cast("float").alias("units"))
banner("Training data: customer x product purchase counts (implicit feedback)")
train.show(5)
print(f"Customer-product pairs: {train.count():,}")

als = ALS(userCol="user", itemCol="item", ratingCol="units", implicitPrefs=True,
          rank=12, maxIter=12, regParam=0.1, alpha=20.0, coldStartStrategy="drop", seed=42)
model = als.fit(train)

banner("Evaluate on Sep - Nov 2026 purchases (top-10 recommendations)")
truth = (test_tx.join(train.select("user").distinct(), "user")       # customers seen in training
         .groupBy("user").agg(F.collect_set("item").alias("actual")))
users = truth.select("user")
recs = (model.recommendForUserSubset(users, 10)
        .withColumn("predicted", F.col("recommendations.item").cast("array<double>")))
popular = [float(r["item"]) for r in train.groupBy("item").agg(F.sum("units").alias("u"))
           .orderBy(F.desc("u")).limit(10).collect()]

evald = (recs.join(truth, "user")
         .withColumn("actual", F.col("actual").cast("array<double>"))
         .withColumn("popular", F.array(*[F.lit(p) for p in popular])))
print(f"Test customers: {evald.count():,}")

results = []
for label, col in [("Popularity baseline (top 10 best sellers)", "popular"), ("ALS model", "predicted")]:
    row = [label]
    for metric in ["precisionAtK", "recallAtK", "ndcgAtK"]:
        ev = RankingEvaluator(predictionCol=col, labelCol="actual", metricName=metric, k=10)
        row.append(round(ev.evaluate(evald), 3))
    hit = (evald.withColumn("hit", (F.size(F.array_intersect(col, "actual")) > 0).cast("double"))
           .agg(F.avg("hit")).collect()[0][0])
    row.append(round(hit, 3))
    results.append(tuple(row))
    print(f"{label:<44} precision@10={row[1]:.3f}  recall@10={row[2]:.3f}  "
          f"NDCG@10={row[3]:.3f}  hit-rate@10={row[4]:.3f}")
save_table(spark.createDataFrame(results, ["model", "precision_at_10", "recall_at_10", "ndcg_at_10",
                                           "hit_rate_at_10"]), "task6c_recommendation_metrics")

banner("Example: one customer's history and their top 5 recommendations")
item_to_pid = spark.createDataFrame(
    [(float(i), p) for i, p in enumerate(indexer_p.labels)], ["item", "product_id"])
example_user = (train.groupBy("user").agg(F.count("*").alias("n")).filter("n BETWEEN 8 AND 15")
                .orderBy("user").first()["user"])
cust_id = indexer_c.labels[int(example_user)]
print(f"Customer {cust_id} bought before Sep 2026:")
(train.filter(F.col("user") == example_user).join(item_to_pid, "item").join(products, "product_id")
 .select("product_name", "category", "units").orderBy(F.desc("units")).show(10, truncate=False))
print(f"Recommended for {cust_id}:")
one = (model.recommendForUserSubset(spark.createDataFrame([(example_user,)], ["user"]), 5)
       .select(F.explode("recommendations").alias("r"))
       .select(F.col("r.item").cast("double").alias("item"), F.round("r.rating", 3).alias("score"))
       .join(item_to_pid, "item").join(products, "product_id")
       .select("product_name", "category", "score").orderBy(F.desc("score")))
one.show(truncate=False)
save_table(one, "task6c_example_recommendations")
spark.stop()
