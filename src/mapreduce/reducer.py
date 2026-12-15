#!/usr/bin/env python3
"""
MapReduce REDUCER (also used as the COMBINER).

Input arrives SORTED by key ("product_name <TAB> quantity"), so all values of
one product are next to each other. The reducer adds them up and writes
"product_name <TAB> total_quantity".
"""
import sys

current_product, total = None, 0
for line in sys.stdin:
    line = line.rstrip("\n")
    if not line:
        continue
    product, qty = line.rsplit("\t", 1)
    if product == current_product:
        total += int(qty)
    else:
        if current_product is not None:
            print(f"{current_product}\t{total}")
        current_product, total = product, int(qty)
if current_product is not None:
    print(f"{current_product}\t{total}")
