"""Create the synthetic online store dataset in data/.

Run:  uv run python scripts/generate_data.py
The seed is fixed, so the result is always the same. All names and numbers are fictional.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DATA = Path(__file__).resolve().parent.parent / "data"
START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")

# city: (share of customers, quantity multiplier)
CITIES = {
    "Jakarta": (0.28, 1.35), "Surabaya": (0.15, 1.10), "Bandung": (0.14, 1.05),
    "Medan": (0.10, 0.95), "Semarang": (0.09, 0.90), "Makassar": (0.08, 0.95),
    "Yogyakarta": (0.08, 0.80), "Denpasar": (0.08, 1.15),
}
FIRST_NAMES = ["Adi", "Agus", "Ayu", "Bayu", "Budi", "Citra", "Dewi", "Dian", "Eka", "Fajar",
               "Fitri", "Gita", "Hadi", "Indah", "Joko", "Kartika", "Lestari", "Maya", "Nanda",
               "Putri", "Rina", "Rizky", "Sari", "Tono", "Wulan", "Yusuf"]
LAST_NAMES = ["Anggraini", "Firmansyah", "Gunawan", "Halim", "Hidayat", "Kurniawan",
              "Lubis", "Maharani", "Nasution", "Nugroho", "Permata", "Pratama", "Purnama",
              "Rahayu", "Saputra", "Setiawan", "Siregar", "Susanto", "Wibowo", "Wijaya"]
# category: (items, minimum price, maximum price, cost ratio)
CATEGORIES = {
    "Electronics": (["Earphone", "Power Bank", "Keyboard", "Speaker", "Smartwatch"], 150_000, 1_500_000, 0.82),
    "Fashion": (["Shirt", "Dress", "Pants", "Jacket", "Shoes"], 80_000, 450_000, 0.55),
    "Home": (["Pan", "Bed Sheet", "Shelf", "Lamp", "Blender"], 50_000, 600_000, 0.65),
    "Beauty": (["Serum", "Sunscreen", "Lipstick", "Face Wash", "Perfume"], 30_000, 250_000, 0.50),
    "Food": (["Coffee", "Chips", "Dates", "Honey", "Chili Sauce"], 15_000, 150_000, 0.70),
}
VARIANTS = ["Basic", "Plus", "Premium", "Mini"]


def make_customers(rng, n=1000):
    cities = list(CITIES)
    share = np.array([CITIES[c][0] for c in cities])
    days = (pd.Timestamp("2025-10-31") - pd.Timestamp("2023-07-01")).days
    df = pd.DataFrame({
        "name": [f"{a} {b}" for a, b in zip(rng.choice(FIRST_NAMES, n), rng.choice(LAST_NAMES, n))],
        "city": rng.choice(cities, n, p=share / share.sum()),
        "signup_date": pd.Timestamp("2023-07-01") + pd.to_timedelta(np.sort(rng.integers(0, days, n)), unit="D"),
        "segment": rng.choice(["Regular", "Silver", "Gold"], n, p=[0.65, 0.25, 0.10]),
    })
    df.insert(0, "customer_id", [f"C{i:04d}" for i in range(1, n + 1)])
    return df


def make_products(rng):
    rows = []
    for category, (items, low, high, ratio) in CATEGORIES.items():
        for item in items:
            for variant in VARIANTS:
                price = int(round(rng.uniform(low, high), -3))
                cost = int(round(price * rng.uniform(ratio - 0.07, ratio + 0.07), -2))
                rows.append((f"{item} {variant}", category, price, cost))
    df = pd.DataFrame(rows, columns=["product_name", "category", "price", "cost"])
    df.insert(0, "product_id", [f"P{i:03d}" for i in range(1, len(df) + 1)])
    return df


def day_weights(days):
    """Relative likelihood of each date: upward trend, weekends, Ramadan, double-date sales."""
    weights = np.linspace(1.0, 1.5, len(days))
    weights *= np.where(days.day_of_week >= 5, 1.25, 1.0)
    for a, b in [("2024-03-11", "2024-04-09"), ("2025-03-01", "2025-03-30")]:
        weights *= np.where((days >= a) & (days <= b), 1.8, 1.0)
    for month, factor in [(9, 2.5), (10, 3.0), (11, 4.0), (12, 6.0)]:
        weights *= np.where((days.month == month) & (days.day == month), factor, 1.0)
    return weights


def make_orders(rng, customers, n=10_000):
    days = pd.date_range(START, END)
    weights = day_weights(days)
    first = np.maximum((customers["signup_date"] - START).dt.days.to_numpy(), 0)
    # about 35% of customers stop buying after 1-10 months
    churned = rng.random(len(customers)) < 0.35
    last = np.where(churned, first + rng.integers(30, 300, len(customers)), len(days) - 1)
    last = np.minimum(last, len(days) - 1)

    active = last - first + 1
    factor = customers["segment"].map({"Regular": 1.0, "Silver": 1.6, "Gold": 2.8}).to_numpy()
    odds = active * factor * rng.gamma(2.0, 0.5, len(customers))
    owner = rng.choice(len(customers), n, p=odds / odds.sum())

    cumulative = np.concatenate([[0.0], np.cumsum(weights)])
    a, b = cumulative[first[owner]], cumulative[last[owner] + 1]
    position = np.searchsorted(cumulative, a + rng.random(n) * (b - a), side="right") - 1
    hour = rng.choice(24, n, p=np.array([1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 7, 8, 6, 5, 5, 5, 6, 8, 11, 12, 9, 5, 2]) / 120)
    moment = days[position] + pd.to_timedelta(hour * 60 + rng.integers(0, 60, n), unit="min")

    df = pd.DataFrame({
        "order_date": moment,
        "customer_id": customers["customer_id"].to_numpy()[owner],
        "payment_method": rng.choice(["E-Wallet", "Bank Transfer", "COD", "Credit Card"], n, p=[0.42, 0.28, 0.20, 0.10]),
        "status": rng.choice(["Completed", "Cancelled", "Returned"], n, p=[0.90, 0.07, 0.03]),
    }).sort_values("order_date", kind="stable", ignore_index=True)
    df.insert(0, "order_id", [f"T{i:05d}" for i in range(1, n + 1)])
    return df


def make_order_items(rng, orders, customers, products):
    n_items = rng.choice([1, 2, 3, 4], len(orders), p=[0.38, 0.33, 0.20, 0.09])
    popularity = rng.gamma(1.5, 1.0, len(products))
    popularity /= popularity.sum()
    chosen = np.concatenate([rng.choice(len(products), k, replace=False, p=popularity) for k in n_items])
    df = pd.DataFrame({
        "order_id": np.repeat(orders["order_id"].to_numpy(), n_items),
        "product_id": products["product_id"].to_numpy()[chosen],
    })
    city = orders["customer_id"].map(customers.set_index("customer_id")["city"])
    factor = city.map({k: v[1] for k, v in CITIES.items()}).to_numpy()
    df["quantity"] = 1 + rng.poisson(0.7 * np.repeat(factor, n_items))
    df["discount"] = rng.choice([0.0, 0.05, 0.10, 0.20], len(df), p=[0.60, 0.18, 0.14, 0.08])
    return df


def make_messy(rng, orders, items, customers, products, n=1200):
    """A deliberately damaged 'raw export' for practising data cleaning."""
    df = (items.merge(orders, on="order_id").merge(customers, on="customer_id")
          .merge(products, on="product_id").drop_duplicates("order_id")
          .sample(n, random_state=SEED).sort_values("order_id", ignore_index=True))

    pattern = rng.choice(["%Y-%m-%d", "%d/%m/%Y"], n, p=[0.7, 0.3])
    dates = [t.strftime(p) for t, p in zip(df["order_date"], pattern)]
    prices = [f"Rp {p:,}".replace(",", ".") if r < 0.6 else str(p)
              for p, r in zip(df["price"], rng.random(n))]
    aliases = {"Jakarta": ["JAKARTA", "jakarta", " Jakarta ", "Jkt"], "Yogyakarta": ["Jogja", "yogyakarta", "YOGYAKARTA"]}
    cities = []
    for c, r in zip(df["city"], rng.random(n)):
        spellings = aliases.get(c, [c.upper(), c.lower(), f" {c} "])
        cities.append(spellings[rng.integers(len(spellings))] if r < 0.4 else c)

    out = pd.DataFrame({
        "Order ID": df["order_id"], "Order Date": dates, "Customer Name": df["name"],
        "City": cities, "Product": df["product_name"], "Price": prices,
        "Quantity": df["quantity"].astype(float), "Payment Method": df["payment_method"],
    })
    for column, share in [("City", 0.04), ("Quantity", 0.05), ("Payment Method", 0.08)]:
        out.loc[rng.choice(n, int(n * share), replace=False), column] = np.nan
    out.loc[rng.choice(n, 6, replace=False), "Quantity"] = [500, 999, 750, 1000, 600, 999]
    out.loc[rng.choice(n, 4, replace=False), "Quantity"] = -1
    repeated = out.iloc[np.sort(rng.choice(n, 40, replace=False))]
    return pd.concat([out, repeated]).sample(frac=1, random_state=SEED)


def main():
    rng = np.random.default_rng(SEED)
    DATA.mkdir(exist_ok=True)
    customers = make_customers(rng)
    products = make_products(rng)
    orders = make_orders(rng, customers)
    items = make_order_items(rng, orders, customers, products)
    tables = {
        "customers": customers, "products": products, "orders": orders,
        "order_items": items,
        "orders_messy": make_messy(rng, orders, items, customers, products),
    }
    for name, df in tables.items():
        df.to_csv(DATA / f"{name}.csv", index=False)
        print(f"{name:<13} {len(df):>6} rows")


if __name__ == "__main__":
    main()
