"""
TASK 6 (approach 4) - Purchasing pattern analysis (market basket) with FP-Growth.

Finds products that are frequently bought in the same order and turns them
into association rules "if a customer buys X they also buy Y", measured by:
  support    - share of all orders that contain the items
  confidence - share of orders with X that also contain Y
  lift       - how many times more likely Y is with X than in general (>1 = real link)

Run:  python src/task6d_market_basket.py
"""

from pyspark.ml.fpm import FPGrowth

from common import F, banner, clean_transactions, get_spark, load_transactions, save_table

spark = get_spark("Task6d_MarketBasket")
tx = clean_transactions(load_transactions(spark))

banner("Baskets: one row per order with the list of products in it")
baskets = tx.groupBy("order_id").agg(F.collect_set("product_name").alias("items"))
baskets.show(5, truncate=False)
n_orders = baskets.count()
multi = baskets.filter(F.size("items") > 1).count()
print(f"Orders: {n_orders:,}   orders with 2+ products: {multi:,} ({100 * multi / n_orders:.0f}%)")

fp = FPGrowth(itemsCol="items", minSupport=0.004, minConfidence=0.15)
model = fp.fit(baskets)

banner("Most frequent itemsets with 2 or more products")
(model.freqItemsets.filter(F.size("items") >= 2)
 .withColumn("support_pct", F.round(100 * F.col("freq") / n_orders, 2))
 .orderBy(F.desc("freq")).show(10, truncate=False))

banner("Association rules, strongest first (by lift)")
rules = (model.associationRules
         .withColumn("if_bought", F.concat_ws(" + ", "antecedent"))
         .withColumn("also_buys", F.concat_ws(" + ", "consequent"))
         .select("if_bought", "also_buys",
                 F.round(100 * F.col("support"), 2).alias("support_pct"),
                 F.round(100 * F.col("confidence"), 1).alias("confidence_pct"),
                 F.round("lift", 1).alias("lift"))
         .orderBy(F.desc("lift")))
rules.show(15, truncate=False)
save_table(rules, "task6d_association_rules")
print(f"Rules found: {rules.count()}")
spark.stop()
