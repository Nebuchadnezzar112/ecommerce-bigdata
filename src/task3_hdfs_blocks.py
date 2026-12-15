"""
TASK 3 - Distributed storage: how HDFS would store these files.

HDFS splits each file into fixed-size blocks (128 MB by default) and stores
each block 3 times (replication factor 3) on different DataNodes.

This script:
 1. Calculates, for every dataset, how many HDFS blocks it would need and how
    much raw disk it would use with replication factor 3.
 2. Shows what that means at production scale (the same data x 1,000).
 3. Shows the same idea inside Spark: Spark splits a file into partitions
    (one partition per block-sized piece) and processes them in parallel.
    We set the split size to 32 MB to imitate small blocks on one laptop.

Run:  python src/task3_hdfs_blocks.py
"""

import math
import os

from common import DATA_DIR, banner, get_spark, path

BLOCK_MB = 128
REPLICATION = 3

banner(f"HDFS block plan (block size {BLOCK_MB} MB, replication factor {REPLICATION})")
print(f"{'file':<20}{'size MB':>10}{'blocks':>8}{'replicas':>10}{'raw disk MB':>13}")
total_size = total_blocks = 0
for fname in sorted(f for f in os.listdir(DATA_DIR) if f.endswith((".csv", ".jsonl"))):
    size_mb = os.path.getsize(os.path.join(DATA_DIR, fname)) / 1024 / 1024
    blocks = max(1, math.ceil(size_mb / BLOCK_MB))
    total_size += size_mb
    total_blocks += blocks
    print(f"{fname:<20}{size_mb:>10.1f}{blocks:>8}{blocks * REPLICATION:>10}{size_mb * REPLICATION:>13.1f}")
print(f"{'TOTAL':<20}{total_size:>10.1f}{total_blocks:>8}{total_blocks * REPLICATION:>10}"
      f"{total_size * REPLICATION:>13.1f}")

banner("At production scale (x1,000 - a few years of a real national retailer)")
big_gb = total_size * 1000 / 1024
big_blocks = math.ceil(total_size * 1000 / BLOCK_MB)
print(f"Data size            : {big_gb:,.0f} GB")
print(f"HDFS blocks          : {big_blocks:,}")
print(f"Block replicas       : {big_blocks * REPLICATION:,}")
print(f"Raw disk needed (x3) : {big_gb * REPLICATION:,.0f} GB")
nodes = max(REPLICATION, math.ceil(big_gb * REPLICATION / 1024))
print(f"DataNodes needed (1 TB disk each, at least {REPLICATION} so replicas sit on different nodes): {nodes}")

banner("Spark reads the clickstream file as parallel partitions (like HDFS blocks)")
spark = get_spark("Task3_Partitions")
spark.conf.set("spark.sql.files.maxPartitionBytes", str(32 * 1024 * 1024))  # 32 MB splits
clicks = spark.read.json(path("clickstream.jsonl"))
size_mb = os.path.getsize(path("clickstream.jsonl")) / 1024 / 1024
print(f"clickstream.jsonl = {size_mb:.0f} MB  ->  {clicks.rdd.getNumPartitions()} partitions of <= 32 MB")
print("Rows held by each partition (each would be processed by its own task):")
counts = clicks.rdd.mapPartitions(lambda it: [sum(1 for _ in it)]).collect()
for i, c in enumerate(counts):
    print(f"  partition {i}: {c:,} events")
spark.stop()
