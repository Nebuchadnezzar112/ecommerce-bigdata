"""
TASK 1 - Big Data identification: measure the 5Vs on the generated data.

Loads all seven datasets with Spark and reports:
  Volume   - rows and size on disk of each dataset
  Velocity - events per day / per hour in the clickstream (average and peak)
  Variety  - structured, semi-structured and unstructured sources and their schemas
  Veracity - duplicates, missing IDs, bad quantities, bot sessions, spam reviews
  Value    - headline business figures the data can produce

Run:  python src/task1_explore_data.py
"""

import os

from common import (F, banner, get_spark, load_clickstream, load_customers, load_products,
                    load_ratings, load_reviews, load_searches, load_transactions, path, save_table)

spark = get_spark("Task1_5Vs")

tx = load_transactions(spark)
datasets = [
    ("customers.csv", "Customer profiles (CRM)", "Structured", "CSV", load_customers(spark)),
    ("products.csv", "Product catalogue and inventory", "Structured", "CSV", load_products(spark)),
    ("transactions.csv", "Customer transactions (orders)", "Structured", "CSV", tx),
    ("ratings.csv", "Product ratings (1-5 stars)", "Structured", "CSV", load_ratings(spark)),
    ("clickstream.jsonl", "Website and app clickstream", "Semi-structured", "JSON Lines (nested)",
     load_clickstream(spark)),
    ("search_logs.jsonl", "Product search logs", "Semi-structured", "JSON Lines", load_searches(spark)),
    ("reviews.jsonl", "Customer reviews (free text)", "Unstructured text", "JSON Lines + free text",
     load_reviews(spark)),
]

# ---------------- VOLUME + VARIETY -----------------------------------------
banner("VOLUME and VARIETY - the seven data sources")
rows = []
total_mb = 0
for fname, source, dtype, fmt, df in datasets:
    size_mb = os.path.getsize(path(fname)) / 1024 / 1024
    total_mb += size_mb
    rows.append((source, fname, dtype, fmt, df.count(), round(size_mb, 1), len(df.columns)))
summary = spark.createDataFrame(rows, ["source", "file", "data_type", "format", "rows",
                                       "size_mb", "columns"])
summary.show(truncate=False)
print(f"Total size on disk: {total_mb:,.1f} MB")
save_table(summary, "task1_sources_volume_variety")

banner("VARIETY - nested schema of a semi-structured clickstream event")
datasets[4][4].printSchema()
datasets[4][4].select("event_type", "page", "device.type", "device.channel",
                      "properties.product_id").show(5, truncate=False)

banner("VARIETY - unstructured review text")
datasets[6][4].select("rating", "review_text").show(5, truncate=False)

# ---------------- VELOCITY -------------------------------------------------
banner("VELOCITY - how fast clickstream events arrive")
clicks = datasets[4][4].withColumn("ts", F.to_timestamp("timestamp"))
per_day = clicks.groupBy(F.to_date("ts").alias("day")).count()
per_hour = clicks.groupBy(F.date_trunc("hour", "ts").alias("hour")).count()
v = per_day.agg(F.round(F.avg("count")).alias("avg_events_per_day"),
                F.max("count").alias("peak_events_per_day")).collect()[0]
h = per_hour.agg(F.max("count").alias("peak_events_per_hour")).collect()[0]
print(f"Average events per day : {int(v['avg_events_per_day']):,}")
print(f"Peak events in one day : {v['peak_events_per_day']:,}")
print(f"Peak events in one hour: {h['peak_events_per_hour']:,}")
print("Busiest days (Black Friday and December promotions):")
per_day.orderBy(F.desc("count")).show(5)

# ---------------- VERACITY -------------------------------------------------
banner("VERACITY - data-quality problems found")
total_tx = tx.count()
dups = total_tx - tx.dropDuplicates().count()
missing = tx.filter(F.col("customer_id").isNull() | (F.col("customer_id") == "")).count()
bad_qty = tx.filter(F.col("quantity") <= 0).count()
sessions = (clicks.groupBy("session_id")
            .agg(F.count("*").alias("events"),
                 (F.max("ts").cast("long") - F.min("ts").cast("long")).alias("seconds")))
bots = sessions.filter((F.col("events") > 60) & (F.col("seconds") < 300)).count()
anon = clicks.filter(F.col("user_id").isNull()).select("session_id").distinct().count()
spam = datasets[6][4].filter(~F.col("verified_purchase")).count()
zero_results = datasets[5][4].filter(F.col("results_count") == 0).count()
quality = spark.createDataFrame([
    ("transactions", "Exact duplicate rows", dups),
    ("transactions", "Missing customer_id", missing),
    ("transactions", "Quantity zero or negative", bad_qty),
    ("clickstream", "Bot-like sessions (>60 events in <5 min)", bots),
    ("clickstream", "Anonymous sessions (no user_id)", anon),
    ("reviews", "Unverified / spam reviews", spam),
    ("search_logs", "Searches with zero results", zero_results),
], ["dataset", "issue", "records"])
quality.show(truncate=False)
save_table(quality, "task1_veracity_issues")

# ---------------- VALUE ----------------------------------------------------
banner("VALUE - headline figures the data can produce")
clean = tx.dropDuplicates().filter((F.col("quantity") > 0) & (F.col("customer_id") != ""))
value = clean.agg(
    F.countDistinct("order_id").alias("orders"),
    F.countDistinct("customer_id").alias("buying_customers"),
    F.round(F.sum(F.col("quantity") * F.col("unit_price") * (1 - F.col("discount_pct"))) / 1e9, 2)
     .alias("revenue_UGX_billion"))
value.show()

spark.stop()
