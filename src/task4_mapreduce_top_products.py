"""
TASK 4 (part A) - Hadoop MapReduce: most frequently purchased products.

A real Hadoop cluster is not needed to see how MapReduce works. This script
runs the SAME mapper.py and reducer.py that Hadoop Streaming would run, and
imitates the framework step by step on this computer:

  1. INPUT SPLITS  - the transactions file is cut into 4 splits (like HDFS blocks)
  2. MAP           - mapper.py runs on every split -> (product, quantity) pairs
  3. COMBINE       - reducer.py runs on each mapper's sorted output (local totals)
  4. SHUFFLE/SORT  - all pairs are grouped and sorted by product name
  5. REDUCE        - reducer.py adds up the totals for each product
  6. OUTPUT        - results sorted by units sold (top-N)

Run:  python src/task4_mapreduce_top_products.py
"""

import os
import subprocess
import sys
import time

from common import TABLE_DIR, banner, path

HERE = os.path.dirname(os.path.abspath(__file__))
MAPPER = os.path.join(HERE, "mapreduce", "mapper.py")
REDUCER = os.path.join(HERE, "mapreduce", "reducer.py")
N_SPLITS = 4


def run(script, text):
    """Pipe text into a Python script and return its output (like Hadoop Streaming)."""
    return subprocess.run([sys.executable, script], input=text, capture_output=True,
                          text=True, encoding="utf-8", check=True).stdout


start = time.time()
with open(path("transactions.csv"), encoding="utf-8") as f:
    header, *lines = f.readlines()

banner("1. INPUT SPLITS")
size = len(lines) // N_SPLITS + 1
splits = [lines[i:i + size] for i in range(0, len(lines), size)]
for i, s in enumerate(splits):
    print(f"Split {i + 1}: {len(s):,} transaction lines")

banner("2. MAP and 3. COMBINE (one mapper per split)")
combined_outputs = []
for i, s in enumerate(splits):
    mapped = run(MAPPER, "".join(s)).splitlines()
    combined = run(REDUCER, "\n".join(sorted(mapped)) + "\n").splitlines()
    combined_outputs.extend(combined)
    print(f"Mapper {i + 1}: emitted {len(mapped):,} (product, quantity) pairs "
          f"-> combiner reduced them to {len(combined)} local totals")
    if i == 0:
        print("   sample map output :", mapped[:3])
        print("   sample combiner   :", combined[:3])

banner("4. SHUFFLE and SORT (group by product)")
shuffled = sorted(combined_outputs)
print(f"{len(shuffled)} pairs sent to the reducer, e.g.:")
for line in shuffled[:6]:
    print("  ", line)

banner("5. REDUCE (sum per product) and 6. OUTPUT (top 10)")
reduced = run(REDUCER, "\n".join(shuffled) + "\n").splitlines()
results = sorted(((p, int(q)) for p, q in (r.rsplit("\t", 1) for r in reduced)),
                 key=lambda kv: kv[1], reverse=True)
print(f"{'rank':<6}{'product':<28}{'units sold':>12}")
for rank, (product, units) in enumerate(results[:10], start=1):
    print(f"{rank:<6}{product:<28}{units:>12,}")

with open(os.path.join(TABLE_DIR, "task4_mapreduce_top_products.csv"), "w", encoding="utf-8") as f:
    f.write("product_name,units_sold\n")
    for product, units in results:
        f.write(f"{product},{units}\n")
print(f"\nMapReduce-style run finished in {time.time() - start:.1f} seconds")
