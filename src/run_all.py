"""
Run the whole project in order and save each script's printed output to
outputs/logs/<script>.txt (useful for the report).

Run:  python src/run_all.py
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(os.path.dirname(HERE), "outputs", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

SCRIPTS = [
    "check_setup.py",
    "generate_data.py",
    "task1_explore_data.py",
    "task3_hdfs_blocks.py",
    "task4_mapreduce_top_products.py",
    "task4_spark_top_products.py",
    "task5_spark_dataframe_sql.py",
    "task6a_customer_segmentation.py",
    "task6b_demand_forecasting.py",
    "task6c_recommendations.py",
    "task6d_market_basket.py",
    "task6e_review_sentiment.py",
    "task7_spark_vs_mapreduce_benchmark.py",
]

start = time.time()
for script in SCRIPTS:
    print(f"\n>>> Running {script} ...", flush=True)
    t0 = time.time()
    result = subprocess.run([sys.executable, os.path.join(HERE, script)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    keep = [ln for ln in result.stdout.splitlines()]
    with open(os.path.join(LOG_DIR, script.replace(".py", ".txt")), "w", encoding="utf-8") as f:
        f.write("\n".join(keep))
    status = "OK" if result.returncode == 0 else "FAILED"
    print(f"    {status} in {time.time() - t0:.0f} s  -> outputs/logs/{script.replace('.py', '.txt')}")
    if result.returncode != 0:
        print(result.stderr[-3000:])
        sys.exit(1)
print(f"\nAll done in {(time.time() - start) / 60:.1f} minutes.")
