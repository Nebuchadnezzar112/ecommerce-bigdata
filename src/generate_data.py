"""
Step 1 - Generate synthetic e-commerce data for the CAI 7200 Big Data project.

Creates a fictional Ugandan online shop ("ShopSmart UG") with seven datasets
of three data types:

  Structured (CSV)        : customers.csv, products.csv, transactions.csv, ratings.csv
  Semi-structured (JSONL) : clickstream.jsonl, search_logs.jsonl
  Unstructured text (JSONL with free text): reviews.jsonl

The data is synthetic (randomly generated with a fixed seed so every run
produces exactly the same files). Realistic patterns are built in on purpose
so the analytics have something to find:
  * customer types (VIP, loyal, regular, occasional, churned)
  * seasonality (weekends, Black Friday, December) and growth over time
  * popular products (a few products sell far more than others)
  * products that are bought together (e.g. smartphone + phone case)
  * data-quality problems (duplicates, missing IDs, bad quantities, bot clicks,
    spam reviews) to demonstrate the "Veracity" V of big data.

Run from the project folder:   python src/generate_data.py
"""

import csv
import json
import os
import random
from datetime import date, datetime, timedelta

import numpy as np

SEED = 42
rng = np.random.default_rng(SEED)
random.seed(SEED)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

START = date(2025, 1, 1)
END = date(2026, 11, 30)
DAYS = (END - START).days + 1
ALL_DATES = [START + timedelta(days=i) for i in range(DAYS)]

N_CUSTOMERS = 5000

REGIONS = ["Kampala", "Wakiso", "Entebbe", "Jinja", "Mbarara",
           "Gulu", "Mbale", "Masaka", "Arua", "Fort Portal"]
REGION_W = [0.30, 0.18, 0.08, 0.08, 0.08, 0.06, 0.06, 0.06, 0.05, 0.05]
AGE_GROUPS = ["18-24", "25-34", "35-44", "45-54", "55+"]
AGE_W = [0.22, 0.38, 0.22, 0.12, 0.06]
PAYMENTS = ["Mobile Money", "Card", "Cash on Delivery"]
PAY_W = [0.62, 0.23, 0.15]
CHANNELS = ["Mobile App", "Website"]
DEVICES = {"Mobile App": ["Android", "iOS"], "Website": ["Desktop", "Mobile Web"]}

# ---------------------------------------------------------------------------
# Product catalogue: (name, brand, price in UGX)
# ---------------------------------------------------------------------------
CATALOGUE = {
    "Electronics": [
        ("Smartphone A15", "Samsung", 650000), ("Smartphone Redmi 13", "Xiaomi", 520000),
        ("Phone Case", "Generic", 25000), ("Screen Protector", "Generic", 15000),
        ("Wireless Mouse", "Logitech", 65000), ("Mouse Pad", "Logitech", 20000),
        ("USB-C Cable", "Anker", 30000), ("Power Bank 20000mAh", "Anker", 140000),
        ("Bluetooth Earbuds", "JBL", 180000), ("Laptop 15 inch", "HP", 2400000),
        ("Laptop Bag", "Targus", 95000), ("Smart TV 43 inch", "Hisense", 1350000),
        ("Printer", "Canon", 480000), ("Printer Ink Cartridge", "Canon", 75000),
        ("Flash Disk 64GB", "SanDisk", 35000),
    ],
    "Fashion": [
        ("Running Shoes", "Nike", 260000), ("Sports Socks 3-pack", "Nike", 30000),
        ("Men's Casual Shirt", "Woolworths", 85000), ("Women's Kitenge Dress", "Local Designer", 120000),
        ("Denim Jeans", "Levi's", 160000), ("Leather Belt", "Generic", 40000),
        ("Handbag", "Local Designer", 140000), ("Sunglasses", "Ray-Ban", 210000),
        ("Wrist Watch", "Casio", 190000), ("School Shoes", "Bata", 75000),
    ],
    "Home & Kitchen": [
        ("Coffee Maker", "Philips", 230000), ("Ground Coffee 500g", "Good African", 28000),
        ("Electric Kettle", "Ramtons", 85000), ("Blender", "Philips", 210000),
        ("Non-stick Pan Set", "Tefal", 175000), ("Dinner Plate Set", "Generic", 90000),
        ("Bed Sheet Set", "Generic", 110000), ("Mosquito Net", "Generic", 35000),
        ("Gas Cooker 2 Burner", "Ramtons", 320000), ("Water Dispenser", "Hisense", 450000),
    ],
    "Beauty & Health": [
        ("Body Lotion 400ml", "Nivea", 22000), ("Shea Butter 250g", "Local", 15000),
        ("Hair Dryer", "Remington", 150000), ("Perfume 100ml", "Generic", 120000),
        ("Toothpaste 3-pack", "Colgate", 18000), ("Face Wash", "Garnier", 26000),
        ("Vitamin C Tablets", "Generic", 35000), ("Digital Thermometer", "Generic", 30000),
    ],
    "Groceries": [
        ("Rice 5kg", "Local", 30000), ("Sugar 2kg", "Kakira", 11000),
        ("Cooking Oil 3L", "Mukwano", 27000), ("Maize Flour 2kg", "Local", 9000),
        ("Tea Leaves 500g", "Kericho Gold", 14000), ("Milk Powder 900g", "Nido", 48000),
        ("Pasta 500g", "Generic", 6000), ("Bottled Water 12-pack", "Rwenzori", 15000),
    ],
    "Books & Stationery": [
        ("Exercise Books 10-pack", "Picfare", 12000), ("Pens Box of 50", "Bic", 25000),
        ("Scientific Calculator", "Casio", 70000), ("Novel - Paperback", "Fountain", 45000),
        ("Python Programming Book", "O'Reilly", 180000), ("School Bag", "Generic", 65000),
    ],
    "Sports & Outdoors": [
        ("Football", "Adidas", 80000), ("Yoga Mat", "Generic", 55000),
        ("Dumbbell Set 10kg", "Generic", 140000), ("Bicycle", "Phoenix", 650000),
        ("Water Bottle", "Generic", 18000), ("Camping Tent", "Generic", 300000),
    ],
}

# Pairs that are often bought together (antecedent -> consequents)
COMPLEMENTS = {
    "Smartphone A15": ["Phone Case", "Screen Protector"],
    "Smartphone Redmi 13": ["Phone Case", "Screen Protector"],
    "Wireless Mouse": ["Mouse Pad"],
    "Laptop 15 inch": ["Laptop Bag", "Wireless Mouse"],
    "Printer": ["Printer Ink Cartridge"],
    "Coffee Maker": ["Ground Coffee 500g"],
    "Running Shoes": ["Sports Socks 3-pack"],
    "Rice 5kg": ["Cooking Oil 3L", "Sugar 2kg"],
    "Tea Leaves 500g": ["Sugar 2kg", "Milk Powder 900g"],
    "Exercise Books 10-pack": ["Pens Box of 50"],
    "Yoga Mat": ["Water Bottle"],
    "Power Bank 20000mAh": ["USB-C Cable"],
}

products = []
pid = 1
for category, items in CATALOGUE.items():
    for name, brand, price in items:
        products.append({
            "product_id": f"P{pid:03d}",
            "product_name": name,
            "category": category,
            "brand": brand,
            "unit_price": price,
            "stock_level": int(rng.integers(0, 500)),
            # hidden "true quality" used to generate ratings (not saved)
            "_quality": float(np.clip(rng.normal(3.75, 0.6), 2.2, 4.8)),
        })
        pid += 1
N_PRODUCTS = len(products)
name_to_product = {p["product_name"]: p for p in products}

# Popularity: cheaper everyday items sell more, plus a Zipf-like random boost
price_arr = np.array([p["unit_price"] for p in products], dtype=float)
boost = rng.zipf(1.6, N_PRODUCTS).clip(1, 30)
popularity = (1.0 / np.sqrt(price_arr / 10000)) * boost
popularity = popularity / popularity.sum()

categories = list(CATALOGUE.keys())
cat_index = {c: [i for i, p in enumerate(products) if p["category"] == c] for c in categories}

# ---------------------------------------------------------------------------
# Daily demand curve: growth trend x weekday x season x promotion days
# ---------------------------------------------------------------------------


def is_black_friday_weekend(d):
    """Last Friday of November and the Saturday and Sunday after it."""
    if d.month != 11:
        return False
    return ((d.weekday() == 4 and d.day >= 24) or (d.weekday() == 5 and d.day >= 25)
            or (d.weekday() == 6 and d.day >= 26))


day_weight = np.ones(DAYS)
for i, d in enumerate(ALL_DATES):
    w = 1.0 + 0.6 * (i / DAYS)                          # business grows ~60% over period
    w *= {4: 1.15, 5: 1.30, 6: 1.20}.get(d.weekday(), 1.0)   # Fri, Sat, Sun busier
    if d.month == 12:
        w *= 1.6 if d.day <= 24 else 1.2                # Christmas season
    if d.month in (1, 2) and d.day <= 20:
        w *= 1.25                                       # back-to-school (Jan-Feb)
    # Black Friday = last Friday of November (+ weekend)
    if is_black_friday_weekend(d):
        w *= 2.5
    day_weight[i] = w

# ---------------------------------------------------------------------------
# Customers with hidden behaviour segments
# ---------------------------------------------------------------------------
SEGMENTS = ["VIP", "Loyal", "Regular", "Occasional", "Churned"]
SEG_W = [0.05, 0.20, 0.35, 0.25, 0.15]
SEG_ORDERS = {"VIP": 28, "Loyal": 12, "Regular": 5, "Occasional": 2, "Churned": 5}
SEG_BASKET = {"VIP": 3.0, "Loyal": 2.3, "Regular": 1.9, "Occasional": 1.6, "Churned": 1.8}

customers = []
for c in range(1, N_CUSTOMERS + 1):
    seg = rng.choice(SEGMENTS, p=SEG_W)
    signup_idx = int(rng.integers(0, int(DAYS * 0.8)))
    if seg == "VIP":
        signup_idx = int(rng.integers(0, int(DAYS * 0.4)))
    churn_idx = DAYS - 1
    if seg == "Churned":
        churn_idx = min(DAYS - 1, signup_idx + int(rng.integers(60, 300)))
    fav = list(rng.choice(categories, size=2, replace=False))
    tier = {"VIP": "Gold", "Loyal": "Silver"}.get(seg, "Bronze")
    if rng.random() < 0.15:  # loyalty tier is only loosely related to behaviour
        tier = rng.choice(["Gold", "Silver", "Bronze"])
    customers.append({
        "customer_id": f"C{c:05d}",
        "age_group": rng.choice(AGE_GROUPS, p=AGE_W),
        "region": rng.choice(REGIONS, p=REGION_W),
        "signup_date": ALL_DATES[signup_idx].isoformat(),
        "loyalty_tier": tier,
        "preferred_channel": rng.choice(CHANNELS, p=[0.68, 0.32]),
        "_segment": seg, "_signup": signup_idx, "_end": churn_idx, "_fav": fav,
    })


def pick_product(fav_categories):
    """70% from a customer's favourite categories, else from the whole shop."""
    if rng.random() < 0.7:
        cat = fav_categories[int(rng.integers(0, len(fav_categories)))]
        idx = cat_index[cat]
        w = popularity[idx] / popularity[idx].sum()
        return products[int(rng.choice(idx, p=w))]
    return products[int(rng.choice(N_PRODUCTS, p=popularity))]


# ---------------------------------------------------------------------------
# Orders -> transactions (one row per order line)
# ---------------------------------------------------------------------------
transactions = []
orders = []          # (order_id, customer, datetime, channel, product_ids)
order_no = 100000
for cust in customers:
    n_orders = int(rng.poisson(SEG_ORDERS[cust["_segment"]]))
    if n_orders == 0:
        continue
    lo, hi = cust["_signup"], cust["_end"]
    window = day_weight[lo:hi + 1]
    day_idx = rng.choice(np.arange(lo, hi + 1), size=n_orders, p=window / window.sum())
    for di in sorted(day_idx):
        order_no += 1
        order_id = f"O{order_no}"
        d = ALL_DATES[int(di)]
        hour = int(rng.choice(range(24), p=np.array(
            [1, 1, 1, 1, 1, 2, 3, 5, 7, 8, 8, 8, 9, 9, 8, 8, 8, 9, 10, 11, 11, 9, 6, 3], float) / 147))
        ts = datetime(d.year, d.month, d.day, hour, int(rng.integers(0, 60)), int(rng.integers(0, 60)))
        channel = cust["preferred_channel"] if rng.random() < 0.85 else rng.choice(CHANNELS)
        payment = rng.choice(PAYMENTS, p=PAY_W)
        promo = d.month == 12 or is_black_friday_weekend(d)
        n_lines = max(1, int(rng.poisson(SEG_BASKET[cust["_segment"]] - 1)) + 1)
        basket = []
        while len(basket) < n_lines:
            p = pick_product(cust["_fav"])
            if p["product_id"] not in [b["product_id"] for b in basket]:
                basket.append(p)
            # complementary products
            for comp in COMPLEMENTS.get(p["product_name"], []):
                if rng.random() < 0.45:
                    cp = name_to_product[comp]
                    if cp["product_id"] not in [b["product_id"] for b in basket]:
                        basket.append(cp)
        orders.append((order_id, cust, ts, channel, [b["product_id"] for b in basket]))
        for line_no, p in enumerate(basket, start=1):
            qty = 1
            if p["unit_price"] < 50000:
                qty = int(rng.choice([1, 2, 3, 4, 5], p=[0.5, 0.25, 0.12, 0.08, 0.05]))
            discount = 0.0
            if promo and rng.random() < 0.5:
                discount = float(rng.choice([0.05, 0.10, 0.15, 0.20]))
            transactions.append({
                "order_id": order_id, "order_line": line_no,
                "customer_id": cust["customer_id"],
                "product_id": p["product_id"], "product_name": p["product_name"],
                "category": p["category"], "quantity": qty,
                "unit_price": p["unit_price"], "discount_pct": discount,
                "order_timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "payment_method": payment, "channel": channel,
                "region": cust["region"],
            })

# --- Veracity problems (deliberate) ----------------------------------------
n_tx = len(transactions)
dup_idx = rng.choice(n_tx, size=int(n_tx * 0.005), replace=False)      # 0.5% duplicates
duplicates = [dict(transactions[i]) for i in dup_idx]
for i in rng.choice(n_tx, size=int(n_tx * 0.003), replace=False):      # 0.3% missing customer
    transactions[i]["customer_id"] = ""
for i in rng.choice(n_tx, size=int(n_tx * 0.002), replace=False):      # 0.2% bad quantity
    transactions[i]["quantity"] = int(rng.choice([0, -1, -2]))
transactions.extend(duplicates)
random.shuffle(transactions)
transactions.sort(key=lambda r: (r["order_timestamp"], r["order_id"], r["order_line"]))

# ---------------------------------------------------------------------------
# Ratings (structured) and reviews (unstructured text)
# ---------------------------------------------------------------------------
POS = {
    "quality": ["The quality is excellent and it works perfectly.",
                "Very good quality, better than I expected.",
                "Solid product, feels durable and well made."],
    "delivery": ["Delivery was fast, it arrived in two days.",
                 "The rider was polite and delivery was on time.",
                 "Quick delivery to {region}, well packaged."],
    "price": ["Great value for money.", "The price was fair compared to shops in town.",
              "Good discount during the promotion."],
}
NEG = {
    "quality": ["Poor quality, it stopped working after a week.",
                "The item looks cheap and not like the picture.",
                "Disappointed, the product is fake and of low quality."],
    "delivery": ["Delivery was very late and nobody called me.",
                 "The package arrived damaged.",
                 "Took over two weeks to reach {region}, terrible delivery."],
    "price": ["Too expensive for what you get.", "Overpriced, I found it cheaper elsewhere.",
              "Not worth the money."],
}
NEUTRAL = ["It is okay, does the job.", "Average product, nothing special.",
           "Works as described but could be better."]
TITLES = {5: ["Excellent!", "Highly recommend", "Love it"], 4: ["Good buy", "Happy with it", "Nice"],
          3: ["It's okay", "Average", "Decent"], 2: ["Not great", "Disappointed", "Could be better"],
          1: ["Terrible", "Waste of money", "Do not buy"]}

ratings, reviews = [], []
review_no = 0
seen_pairs = set()
cust_by_id = {c["customer_id"]: c for c in customers}
for t in transactions:
    key = (t["customer_id"], t["product_id"])
    if not t["customer_id"] or key in seen_pairs or rng.random() > 0.35:
        continue
    seen_pairs.add(key)
    prod = products[int(t["product_id"][1:]) - 1]
    r = int(np.clip(round(rng.normal(prod["_quality"], 1.1)), 1, 5))
    rdate = (datetime.strptime(t["order_timestamp"], "%Y-%m-%d %H:%M:%S")
             + timedelta(days=int(rng.integers(2, 20)))).date().isoformat()
    ratings.append({"customer_id": t["customer_id"], "product_id": t["product_id"],
                    "rating": r, "rating_date": rdate})
    if rng.random() < 0.55:  # most raters also write text
        review_no += 1
        region = cust_by_id[t["customer_id"]]["region"]
        aspects = list(rng.choice(["quality", "delivery", "price"],
                                  size=int(rng.integers(1, 3)), replace=False))
        u = rng.random()
        if r >= 4:
            if u < 0.15:     # happy overall but complains about one thing
                parts = [random.choice(POS[aspects[0]]), random.choice(NEG[random.choice(["delivery", "price"])])]
            elif u < 0.24:   # short / neutral text that does not reveal the stars
                parts = [random.choice(NEUTRAL)]
            elif u < 0.27:   # text and stars disagree (real-world label noise)
                parts = [random.choice(NEG[aspects[0]])]
            else:
                parts = [random.choice(POS[a]) for a in aspects]
        elif r <= 2:
            if u < 0.15:     # unhappy but praises one thing
                parts = [random.choice(NEG[aspects[0]]), random.choice(POS[random.choice(["delivery", "price"])])]
            elif u < 0.24:
                parts = [random.choice(NEUTRAL)]
            elif u < 0.27:
                parts = [random.choice(POS[aspects[0]])]
            else:
                parts = [random.choice(NEG[a]) for a in aspects]
        else:
            parts = [random.choice(NEUTRAL)] + [random.choice(random.choice([POS, NEG])[aspects[0]])]
        text = " ".join(parts).replace("{region}", region)
        reviews.append({"review_id": f"R{review_no:06d}", "customer_id": t["customer_id"],
                        "product_id": t["product_id"], "rating": r,
                        "title": random.choice(TITLES[r]), "review_text": text,
                        "review_date": rdate, "verified_purchase": True})

# Spam / fake reviews (veracity): unverified, generic, extreme ratings
for _ in range(150):
    review_no += 1
    p = products[int(rng.integers(0, N_PRODUCTS))]
    reviews.append({"review_id": f"R{review_no:06d}",
                    "customer_id": f"C{int(rng.integers(90000, 99999)):05d}",
                    "product_id": p["product_id"], "rating": 5, "title": "BEST BEST BEST",
                    "review_text": "Best product ever!!! Buy now!!! Visit my page for cheap deals!!!",
                    "review_date": ALL_DATES[int(rng.integers(0, DAYS))].isoformat(),
                    "verified_purchase": False})

# ---------------------------------------------------------------------------
# Clickstream (semi-structured JSON events) and search logs
# ---------------------------------------------------------------------------
SEARCH_TERMS = {p["product_name"]: [p["product_name"].lower(), p["category"].lower().split(" ")[0],
                                    p["brand"].lower()] for p in products}
UNMET_SEARCHES = ["iphone 16", "playstation 5", "solar panel", "air conditioner",
                  "baby diapers", "office chair", "gaming laptop", "smart watch"]

click_path = os.path.join(DATA_DIR, "clickstream.jsonl")
search_path = os.path.join(DATA_DIR, "search_logs.jsonl")
n_events = n_searches = 0
session_no = 0
with open(click_path, "w", encoding="utf-8") as fc, open(search_path, "w", encoding="utf-8") as fs:

    def write_session(user_id, start_ts, channel, viewed, purchased_order=None, is_bot=False):
        global n_events, n_searches, session_no
        session_no += 1
        sid = f"S{session_no:07d}"
        device = random.choice(DEVICES[channel])
        ts = start_ts
        events = [("page_view", "/home", None)]
        for prod_id in viewed:
            p = products[int(prod_id[1:]) - 1]
            if rng.random() < 0.6:
                term = random.choice(SEARCH_TERMS[p["product_name"]])
                events.append(("search", f"/search?q={term.replace(' ', '+')}", None))
                fs.write(json.dumps({"search_id": f"Q{n_searches + 1:07d}", "session_id": sid,
                                     "user_id": user_id, "query": term, "results_count": int(rng.integers(3, 60)),
                                     "clicked_product_id": prod_id,
                                     "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
                n_searches += 1
            events.append(("product_view", f"/product/{prod_id}", prod_id))
            if purchased_order is not None or rng.random() < 0.25:
                events.append(("add_to_cart", f"/cart/add/{prod_id}", prod_id))
        if not is_bot and rng.random() < 0.08:
            term = random.choice(UNMET_SEARCHES)
            fs.write(json.dumps({"search_id": f"Q{n_searches + 1:07d}", "session_id": sid,
                                 "user_id": user_id, "query": term, "results_count": 0,
                                 "clicked_product_id": None,
                                 "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
            n_searches += 1
        if purchased_order is not None:
            events += [("checkout", "/checkout", None), ("purchase", f"/order/{purchased_order}", None)]
        for etype, page, prod_id in events:
            ts += timedelta(seconds=int(rng.integers(1, 4) if is_bot else rng.integers(5, 180)))
            ev = {"event_id": f"E{n_events + 1:08d}", "session_id": sid, "user_id": user_id,
                  "event_type": etype, "page": page, "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
                  "device": {"type": device, "channel": channel},
                  "properties": {"product_id": prod_id} if prod_id else {}}
            if purchased_order is not None and etype == "purchase":
                ev["properties"] = {"order_id": purchased_order}
            fc.write(json.dumps(ev) + "\n")
            n_events += 1

    # sessions that ended in a purchase
    for order_id, cust, ts, channel, basket in orders:
        extra = [products[int(rng.choice(N_PRODUCTS, p=popularity))]["product_id"]
                 for _ in range(int(rng.integers(0, 3)))]
        write_session(cust["customer_id"], ts - timedelta(minutes=int(rng.integers(5, 40))),
                      channel, extra + basket, purchased_order=order_id)
    # browsing-only sessions (no purchase) - about 1.5x the number of orders
    for _ in range(int(len(orders) * 1.5)):
        cust = customers[int(rng.integers(0, N_CUSTOMERS))]
        di = int(rng.choice(DAYS, p=day_weight / day_weight.sum()))
        ts = datetime.combine(ALL_DATES[di], datetime.min.time()) + timedelta(minutes=int(rng.integers(0, 1440)))
        viewed = [pick_product(cust["_fav"])["product_id"] for _ in range(int(rng.integers(1, 5)))]
        user = cust["customer_id"] if rng.random() < 0.7 else None   # anonymous visitors
        write_session(user, ts, cust["preferred_channel"], viewed)
    # bot traffic (veracity): very fast, very many product views
    for _ in range(300):
        di = int(rng.integers(0, DAYS))
        ts = datetime.combine(ALL_DATES[di], datetime.min.time()) + timedelta(minutes=int(rng.integers(0, 1440)))
        viewed = [products[int(rng.integers(0, N_PRODUCTS))]["product_id"] for _ in range(40)]
        write_session(None, ts, "Website", viewed, is_bot=True)

# ---------------------------------------------------------------------------
# Write the structured files
# ---------------------------------------------------------------------------


def write_csv(name, rows, fields):
    with open(os.path.join(DATA_DIR, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


write_csv("customers.csv", customers,
          ["customer_id", "age_group", "region", "signup_date", "loyalty_tier", "preferred_channel"])
write_csv("products.csv", products,
          ["product_id", "product_name", "category", "brand", "unit_price", "stock_level"])
write_csv("transactions.csv", transactions,
          ["order_id", "order_line", "customer_id", "product_id", "product_name", "category",
           "quantity", "unit_price", "discount_pct", "order_timestamp", "payment_method",
           "channel", "region"])
write_csv("ratings.csv", ratings, ["customer_id", "product_id", "rating", "rating_date"])
with open(os.path.join(DATA_DIR, "reviews.jsonl"), "w", encoding="utf-8") as f:
    for r in reviews:
        f.write(json.dumps(r) + "\n")

print("Synthetic data written to:", DATA_DIR)
print(f"  customers.csv      {len(customers):>9,} rows")
print(f"  products.csv       {len(products):>9,} rows")
print(f"  transactions.csv   {len(transactions):>9,} rows ({len(orders):,} orders)")
print(f"  ratings.csv        {len(ratings):>9,} rows")
print(f"  reviews.jsonl      {len(reviews):>9,} reviews")
print(f"  clickstream.jsonl  {n_events:>9,} events ({session_no:,} sessions)")
print(f"  search_logs.jsonl  {n_searches:>9,} searches")
