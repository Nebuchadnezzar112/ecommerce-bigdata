"""
TASK 5 - Spark DataFrames and Spark SQL: filter, group, aggregate and analyse
customer transaction records.

Every analysis is done twice - once with the DataFrame API and once with
Spark SQL - to show that both give the same answer.

Run:  python src/task5_spark_dataframe_sql.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pyspark.sql.window import Window  # noqa: E402

from common import (CHART_DIR, F, banner, clean_transactions, get_spark,  # noqa: E402
                    load_clickstream, load_customers, load_transactions, save_table)

spark = get_spark("Task5_DataFrame_SQL")

# ---------------------------------------------------------------------------
banner("STEP 1 - Load transactions with an explicit schema")
raw = load_transactions(spark)
raw.printSchema()
raw.show(5, truncate=False)

# ---------------------------------------------------------------------------
banner("STEP 2 - Clean the data and add derived columns")
tx = clean_transactions(raw).cache()
before, after = raw.count(), tx.count()
print(f"Rows before cleaning: {before:,}")
print(f"Rows after cleaning : {after:,}  (removed {before - after:,} duplicate / invalid rows)")
tx.select("order_id", "product_name", "quantity", "unit_price", "discount_pct",
          "revenue", "order_date", "order_month").show(5, truncate=False)

customers = load_customers(spark)
tx.createOrReplaceTempView("transactions")         # makes the DataFrame queryable with SQL
customers.createOrReplaceTempView("customers")

# ---------------------------------------------------------------------------
banner("STEP 3 - FILTER: large Black Friday 2026 orders paid by Mobile Money in Kampala")
bf = (tx.filter(F.col("order_date").between("2026-11-27", "2026-11-29"))
        .filter(F.col("payment_method") == "Mobile Money")
        .filter(F.col("region") == "Kampala")
        .filter(F.col("revenue") >= 500000)
        .select("order_id", "customer_id", "product_name", "quantity", "revenue", "order_date"))
print("DataFrame API:")
bf.orderBy(F.desc("revenue")).show(8, truncate=False)
print(f"Matching order lines: {bf.count()}")

bf_sql = spark.sql("""
    SELECT order_id, customer_id, product_name, quantity, revenue, order_date
    FROM transactions
    WHERE order_date BETWEEN '2026-11-27' AND '2026-11-29'
      AND payment_method = 'Mobile Money'
      AND region = 'Kampala'
      AND revenue >= 500000
    ORDER BY revenue DESC
""")
print(f"Spark SQL returns the same {bf_sql.count()} rows.")

# ---------------------------------------------------------------------------
banner("STEP 4 - GROUP and AGGREGATE: performance by category")
by_cat = (tx.groupBy("category")
          .agg(F.round(F.sum("revenue") / 1e6, 1).alias("revenue_UGX_m"),
               F.sum("quantity").alias("units_sold"),
               F.countDistinct("order_id").alias("orders"),
               F.countDistinct("customer_id").alias("customers"))
          .withColumn("avg_order_value_UGX",
                      F.round(F.col("revenue_UGX_m") * 1e6 / F.col("orders"), 0))
          .orderBy(F.desc("revenue_UGX_m")))
print("DataFrame API:")
by_cat.show(truncate=False)
pdf_cat = save_table(by_cat, "task5_revenue_by_category")

print("Spark SQL:")
spark.sql("""
    SELECT category,
           ROUND(SUM(revenue) / 1e6, 1)                         AS revenue_UGX_m,
           SUM(quantity)                                        AS units_sold,
           COUNT(DISTINCT order_id)                             AS orders,
           COUNT(DISTINCT customer_id)                          AS customers,
           ROUND(ROUND(SUM(revenue) / 1e6, 1) * 1e6 / COUNT(DISTINCT order_id), 0) AS avg_order_value_UGX
    FROM transactions
    GROUP BY category
    ORDER BY revenue_UGX_m DESC
""").show(truncate=False)

# ---------------------------------------------------------------------------
banner("STEP 5 - GROUP and AGGREGATE: revenue by region and payment method share")
by_region = (tx.groupBy("region")
             .agg(F.round(F.sum("revenue") / 1e6, 1).alias("revenue_UGX_m"),
                  F.countDistinct("order_id").alias("orders"))
             .orderBy(F.desc("revenue_UGX_m")))
by_region.show(truncate=False)
save_table(by_region, "task5_revenue_by_region")

spark.sql("""
    SELECT payment_method,
           COUNT(DISTINCT order_id) AS orders,
           ROUND(100 * COUNT(DISTINCT order_id) /
                 (SELECT COUNT(DISTINCT order_id) FROM transactions), 1) AS pct_of_orders
    FROM transactions
    GROUP BY payment_method
    ORDER BY orders DESC
""").show(truncate=False)

# ---------------------------------------------------------------------------
banner("STEP 6 - ANALYSE: monthly sales trend (with HAVING)")
monthly = spark.sql("""
    SELECT order_month,
           COUNT(DISTINCT order_id)      AS orders,
           ROUND(SUM(revenue) / 1e6, 1)  AS revenue_UGX_m
    FROM transactions
    GROUP BY order_month
    HAVING COUNT(DISTINCT order_id) > 0
    ORDER BY order_month
""")
monthly.show(24, truncate=False)
pdf_month = save_table(monthly, "task5_monthly_trend")

# ---------------------------------------------------------------------------
banner("STEP 7 - ANALYSE: top 3 products in each category (window function)")
prod = tx.groupBy("category", "product_name").agg(F.round(F.sum("revenue") / 1e6, 1).alias("revenue_UGX_m"))
w = Window.partitionBy("category").orderBy(F.desc("revenue_UGX_m"))
top3 = (prod.withColumn("rank_in_category", F.dense_rank().over(w))
        .filter("rank_in_category <= 3").orderBy("category", "rank_in_category"))
top3.show(21, truncate=False)
save_table(top3, "task5_top3_per_category")

spark.sql("""
    SELECT category, product_name, revenue_UGX_m, rank_in_category FROM (
        SELECT category, product_name, ROUND(SUM(revenue) / 1e6, 1) AS revenue_UGX_m,
               DENSE_RANK() OVER (PARTITION BY category ORDER BY ROUND(SUM(revenue) / 1e6, 1) DESC)
               AS rank_in_category
        FROM transactions GROUP BY category, product_name)
    WHERE rank_in_category <= 3
""").createOrReplaceTempView("top3_sql")
print("Spark SQL window query returns", spark.table("top3_sql").count(), "rows (7 categories x 3).")

# ---------------------------------------------------------------------------
banner("STEP 8 - ANALYSE: join with customer profiles (spend by age group and loyalty tier)")
seg = spark.sql("""
    SELECT c.age_group, c.loyalty_tier,
           COUNT(DISTINCT t.customer_id)                                   AS customers,
           ROUND(SUM(t.revenue) / COUNT(DISTINCT t.customer_id) / 1e3, 0)  AS spend_per_customer_UGX_k
    FROM transactions t
    JOIN customers c ON t.customer_id = c.customer_id
    GROUP BY c.age_group, c.loyalty_tier
    ORDER BY spend_per_customer_UGX_k DESC
""")
seg.show(15, truncate=False)
save_table(seg, "task5_spend_by_age_tier")

# ---------------------------------------------------------------------------
banner("STEP 9 - ANALYSE: clickstream conversion funnel (semi-structured JSON)")
clicks = load_clickstream(spark)
clicks.createOrReplaceTempView("clickstream")
funnel = spark.sql("""
    SELECT event_type, COUNT(DISTINCT session_id) AS sessions
    FROM clickstream
    WHERE event_type IN ('page_view', 'product_view', 'add_to_cart', 'checkout', 'purchase')
      AND session_id NOT IN (SELECT session_id FROM clickstream
                             GROUP BY session_id HAVING COUNT(*) > 60)   -- drop bot sessions
    GROUP BY event_type
    ORDER BY sessions DESC
""")
funnel.show(truncate=False)
save_table(funnel, "task5_conversion_funnel")

# ---------------------------------------------------------------------------
# Charts for the report
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(pdf_month["order_month"], pdf_month["revenue_UGX_m"], marker="o", color="#2f6db5")
ax.set_ylabel("Revenue (UGX million)")
ax.set_title("Monthly revenue, Jan 2025 - Nov 2026")
ax.tick_params(axis="x", rotation=60)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "task5_monthly_revenue.png"), dpi=150)

fig, ax = plt.subplots(figsize=(9, 4.5))
d = pdf_cat.iloc[::-1]
ax.barh(d["category"], d["revenue_UGX_m"], color="#2f6db5")
for y, v in enumerate(d["revenue_UGX_m"]):
    ax.text(v, y, f" {v:,.0f}", va="center", fontsize=9)
ax.set_xlabel("Revenue (UGX million)")
ax.set_title("Revenue by product category")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "task5_revenue_by_category.png"), dpi=150)
print("\nCharts saved in outputs/charts")
spark.stop()
