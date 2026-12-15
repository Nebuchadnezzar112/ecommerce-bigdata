"""
Shared helpers used by every Spark script in this project.

* get_spark()  - starts a local Spark session that works on Windows, macOS and Linux
* load_*()     - read each dataset with an explicit schema
* clean_transactions() - the data-cleaning step (Veracity)
* save_table() - saves a small Spark result to outputs/tables as CSV (via pandas,
                 so no Hadoop winutils.exe is needed on Windows)
* banner()     - prints a clear heading so screenshots are easy to read
"""

import os
import sys

# Make Spark use the same Python that is running this script (avoids the
# common Windows error "Python worker failed to connect back").
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F  # noqa: E402
from pyspark.sql.types import (StructType, StructField, StringType, IntegerType,  # noqa: E402
                               LongType, DoubleType, DateType, BooleanType)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
TABLE_DIR = os.path.join(PROJECT_DIR, "outputs", "tables")
CHART_DIR = os.path.join(PROJECT_DIR, "outputs", "charts")
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)


def path(name):
    """Full path of a data file. In a real cluster this would be an HDFS path,
    e.g. hdfs://namenode:9000/datalake/raw/transactions/transactions.csv"""
    return os.path.join(DATA_DIR, name)


def get_spark(app_name):
    spark = (SparkSession.builder
             .appName(app_name)
             # 4 worker threads on this computer (acts like a 4-core cluster). A fixed number,
             # rather than local[*], makes Spark split the data the same way on every
             # computer, so every run gives exactly the same results.
             .master("local[4]")
             .config("spark.default.parallelism", "4")
             .config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.host", "localhost")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def banner(title):
    line = "=" * 78
    print(f"\n{line}\n {title}\n{line}")


# ---------------------------------------------------------------------------
# Schemas (defining them avoids a slow extra pass to guess the column types)
# ---------------------------------------------------------------------------
TRANSACTION_SCHEMA = StructType([
    StructField("order_id", StringType()),
    StructField("order_line", IntegerType()),
    StructField("customer_id", StringType()),
    StructField("product_id", StringType()),
    StructField("product_name", StringType()),
    StructField("category", StringType()),
    StructField("quantity", IntegerType()),
    StructField("unit_price", LongType()),
    StructField("discount_pct", DoubleType()),
    StructField("order_timestamp", StringType()),
    StructField("payment_method", StringType()),
    StructField("channel", StringType()),
    StructField("region", StringType()),
])

CUSTOMER_SCHEMA = StructType([
    StructField("customer_id", StringType()),
    StructField("age_group", StringType()),
    StructField("region", StringType()),
    StructField("signup_date", DateType()),
    StructField("loyalty_tier", StringType()),
    StructField("preferred_channel", StringType()),
])

PRODUCT_SCHEMA = StructType([
    StructField("product_id", StringType()),
    StructField("product_name", StringType()),
    StructField("category", StringType()),
    StructField("brand", StringType()),
    StructField("unit_price", LongType()),
    StructField("stock_level", IntegerType()),
])

RATING_SCHEMA = StructType([
    StructField("customer_id", StringType()),
    StructField("product_id", StringType()),
    StructField("rating", IntegerType()),
    StructField("rating_date", DateType()),
])

REVIEW_SCHEMA = StructType([
    StructField("review_id", StringType()),
    StructField("customer_id", StringType()),
    StructField("product_id", StringType()),
    StructField("rating", IntegerType()),
    StructField("title", StringType()),
    StructField("review_text", StringType()),
    StructField("review_date", DateType()),
    StructField("verified_purchase", BooleanType()),
])


def load_transactions(spark):
    return spark.read.csv(path("transactions.csv"), header=True, schema=TRANSACTION_SCHEMA)


def load_customers(spark):
    return spark.read.csv(path("customers.csv"), header=True, schema=CUSTOMER_SCHEMA)


def load_products(spark):
    return spark.read.csv(path("products.csv"), header=True, schema=PRODUCT_SCHEMA)


def load_ratings(spark):
    return spark.read.csv(path("ratings.csv"), header=True, schema=RATING_SCHEMA)


def load_reviews(spark):
    return spark.read.json(path("reviews.jsonl"), schema=REVIEW_SCHEMA)


def load_clickstream(spark):
    return spark.read.json(path("clickstream.jsonl"))


def load_searches(spark):
    return spark.read.json(path("search_logs.jsonl"))


def clean_transactions(tx):
    """Fix the data-quality (Veracity) problems and add derived columns."""
    return (tx
            .dropDuplicates()                                   # exact duplicate rows
            .filter(F.col("customer_id").isNotNull() & (F.col("customer_id") != ""))
            .filter(F.col("quantity") > 0)                      # remove 0 / negative quantities
            .withColumn("order_ts", F.to_timestamp("order_timestamp"))
            .withColumn("order_date", F.to_date("order_ts"))
            .withColumn("order_month", F.date_format("order_ts", "yyyy-MM"))
            .withColumn("revenue",
                        F.round(F.col("quantity") * F.col("unit_price") * (1 - F.col("discount_pct")), 0)))


def save_table(df, name, limit=None):
    """Save a (small) Spark DataFrame to outputs/tables/<name>.csv using pandas."""
    pdf = (df.limit(limit) if limit else df).toPandas()
    out = os.path.join(TABLE_DIR, f"{name}.csv")
    pdf.to_csv(out, index=False)
    return pdf
