"""
Step 0 - Check that Python, Java and PySpark are installed correctly.

Run:  python src/check_setup.py
"""

import os
import platform
import shutil
import subprocess
import sys

print("Python  :", sys.version.split()[0], "-", sys.executable)
print("System  :", platform.system(), platform.release())

java = shutil.which("java")
print("JAVA_HOME:", os.environ.get("JAVA_HOME", "(not set)"))
if not java:
    sys.exit("ERROR: Java not found. Install Java 17 (Temurin) and restart VS Code.")
out = subprocess.run([java, "-version"], capture_output=True, text=True)
print("Java    :", (out.stderr or out.stdout).splitlines()[0])

try:
    import pyspark
    print("PySpark :", pyspark.__version__)
except ImportError:
    sys.exit("ERROR: PySpark not installed. Run:  pip install -r requirements.txt")

from common import get_spark  # noqa: E402

spark = get_spark("SetupCheck")
df = spark.createDataFrame([(1, "Spark"), (2, "works")], ["id", "word"])
df.show()
print("Spark version:", spark.version, "- setup is OK")
spark.stop()
