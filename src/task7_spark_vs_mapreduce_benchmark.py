"""
TASK 7 - Why Spark beats MapReduce for iterative analytics: an in-memory test.

MapReduce writes results to disk after every job and must re-read the input
from disk for every new pass. Spark can keep data in memory (cache) and reuse
it. Machine-learning algorithms (K-means, ALS, GBT) make MANY passes over the
same data, so this difference matters a lot.

This script runs the same 5-pass job over the 170 MB clickstream file twice:
  A) "MapReduce style": every pass re-reads and re-parses the JSON from disk
  B) "Spark style"    : parse once, cache in memory, reuse for every pass

Run:  python src/task7_spark_vs_mapreduce_benchmark.py
"""

import time

from common import F, banner, get_spark, path, save_table

spark = get_spark("Task7_Benchmark")
PASSES = 5


def one_pass(df, i):
    # a different aggregation on each pass, like the steps of an iterative algorithm
    col = ["event_type", "device.type", "device.channel", "event_type", "device.type"][i]
    return df.groupBy(col).agg(F.count("*").alias("n")).collect()


banner(f"A) Disk-based, MapReduce style: re-read the file on each of {PASSES} passes")
times_a = []
for i in range(PASSES):
    t0 = time.time()
    one_pass(spark.read.json(path("clickstream.jsonl")), i)
    times_a.append(time.time() - t0)
    print(f"  pass {i + 1}: {times_a[-1]:.2f} s")

banner(f"B) In-memory, Spark style: read once, cache, reuse for {PASSES} passes")
t0 = time.time()
cached = spark.read.json(path("clickstream.jsonl")).cache()
cached.count()                               # loads the data into memory
load_time = time.time() - t0
print(f"  load + cache: {load_time:.2f} s")
times_b = []
for i in range(PASSES):
    t0 = time.time()
    one_pass(cached, i)
    times_b.append(time.time() - t0)
    print(f"  pass {i + 1}: {times_b[-1]:.2f} s")

total_a, total_b = sum(times_a), load_time + sum(times_b)
banner("Result")
print(f"Disk-based total : {total_a:.1f} s")
print(f"In-memory total  : {total_b:.1f} s  (including the one-time load)")
print(f"Average pass     : {sum(times_a) / PASSES:.2f} s from disk vs {sum(times_b) / PASSES:.2f} s from memory "
      f"-> {sum(times_a) / max(sum(times_b), 1e-9):.0f}x faster per pass")
save_table(spark.createDataFrame(
    [("Disk-based (MapReduce style)", round(total_a, 1), round(sum(times_a) / PASSES, 2)),
     ("In-memory cache (Spark style)", round(total_b, 1), round(sum(times_b) / PASSES, 2))],
    ["approach", "total_seconds", "avg_seconds_per_pass"]), "task7_benchmark")
print("\nTimes depend on your computer; the gap grows with more passes and more data.")
spark.stop()
