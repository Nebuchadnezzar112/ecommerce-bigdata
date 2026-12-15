#!/usr/bin/env python3
"""
MapReduce MAPPER - most frequently purchased products.

Reads transaction lines (CSV) from standard input and writes one
"product_name <TAB> quantity" pair per valid line to standard output.
This is exactly the format Hadoop Streaming expects, so the same file can be
used on a real Hadoop cluster:

  hadoop jar hadoop-streaming.jar -files mapper.py,reducer.py \
      -mapper mapper.py -combiner reducer.py -reducer reducer.py \
      -input /datalake/raw/transactions -output /datalake/output/product_units
"""
import csv
import sys

COLUMNS = ["order_id", "order_line", "customer_id", "product_id", "product_name", "category",
           "quantity", "unit_price", "discount_pct", "order_timestamp", "payment_method",
           "channel", "region"]

for row in csv.reader(sys.stdin):
    if len(row) != len(COLUMNS) or row[0] == "order_id":   # skip header / malformed lines
        continue
    rec = dict(zip(COLUMNS, row))
    if not rec["customer_id"]:                               # skip lines with no customer
        continue
    try:
        qty = int(rec["quantity"])
    except ValueError:
        continue
    if qty > 0:                                              # skip returns / bad quantities
        print(f"{rec['product_name']}\t{qty}")
