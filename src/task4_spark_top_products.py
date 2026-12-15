"""
TASK 4 (part B) - Apache Spark: most frequently purchased products.

Solves the same problem as the MapReduce job twice:
  1. with the Spark RDD API (map + reduceByKey - the MapReduce idea in Spark)
  2. with the Spark DataFrame API (the recommended way)
and saves a bar chart of the top 10 products.

Run:  python src/task4_spark_top_products.py
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import (CHART_DIR, F, banner, clean_transactions, get_spark,  # noqa: E402
                    load_transactions, path, save_table)

spark = get_spark("Task4_TopProducts")
sc = spark.sparkContext

# ---------------- 1. RDD version -------------------------------------------
banner("Spark RDD: map -> reduceByKey -> sortBy")
t0 = time.time()
lines = sc.textFile(path("transactions.csv"))
header = lines.first()
top_rdd = (lines
           .filter(lambda l: l != header)
           .map(lambda l: l.split(","))
           .filter(lambda f: len(f) == 13 and f[2] != "" and f[6].lstrip("-").isdigit())
           .map(lambda f: (f[4], int(f[6])))              # MAP: (product, quantity)
           .filter(lambda kv: kv[1] > 0)
           .reduceByKey(lambda a, b: a + b)               # COMBINE + SHUFFLE + REDUCE
           .sortBy(lambda kv: kv[1], ascending=False))
print(f"Partitions used: {lines.getNumPartitions()}")
for rank, (product, units) in enumerate(top_rdd.take(10), start=1):
    print(f"{rank:<4}{product:<28}{units:>10,}")
print(f"RDD job time: {time.time() - t0:.1f} s")

# ---------------- 2. DataFrame version -------------------------------------
banner("Spark DataFrame: groupBy -> agg -> orderBy")
t0 = time.time()
tx = clean_transactions(load_transactions(spark))
top_df = (tx.groupBy("product_id", "product_name", "category")
          .agg(F.sum("quantity").alias("units_sold"),
               F.countDistinct("order_id").alias("num_orders"),
               F.round(F.sum("revenue") / 1e6, 1).alias("revenue_UGX_m"))
          .orderBy(F.desc("units_sold")))
top_df.show(10, truncate=False)
print(f"DataFrame job time: {time.time() - t0:.1f} s")
pdf = save_table(top_df, "task4_spark_top_products")

print("Note: the DataFrame version first removes the duplicate rows, missing customer IDs and\n"
      "bad quantities (clean_transactions), so its totals are slightly lower than the RDD and\n"
      "MapReduce totals, which only skip missing IDs and bad quantities.")

# ---------------- chart ----------------------------------------------------
top10 = pdf.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(top10["product_name"], top10["units_sold"], color="#2f6db5")
for y, v in enumerate(top10["units_sold"]):
    ax.text(v, y, f" {v:,}", va="center", fontsize=9)
ax.set_xlabel("Units sold (Jan 2025 - Nov 2026)")
ax.set_title("Top 10 most frequently purchased products")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
out = os.path.join(CHART_DIR, "task4_top10_products.png")
plt.savefig(out, dpi=150)
print(f"\nChart saved: {out}")
spark.stop()
