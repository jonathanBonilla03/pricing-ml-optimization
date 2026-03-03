import pandas as pd
import numpy as np

np.random.seed(42)
n = 10000

categories = ["Power Tools", "Hand Tools", "Accessories"]
brands = ["BrandA", "BrandB", "BrandC"]

df = pd.DataFrame({
    "sku": [f"SKU-{i:05d}" for i in range(n)],
    "category": np.random.choice(categories, n),
    "brand": np.random.choice(brands, n),
    "base_price": np.random.uniform(50, 500, n).round(2),
    "discount_pct": np.random.choice([0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30], n),
    "month": np.random.randint(1, 13, n),
    "stock_level": np.random.randint(0, 200, n),
})

df["final_price"] = (df["base_price"] * (1 - df["discount_pct"])).round(2)

# Seasonality + price sensitivity + discount lift + noise
seasonality = np.sin(df["month"] * (2 * np.pi / 12))
noise = np.random.normal(0, 6, n)

df["units_sold"] = (
    180
    - 0.28 * df["final_price"]
    + 55 * df["discount_pct"]
    + 18 * seasonality
    + noise
).clip(lower=0).round(0).astype(int)

# Optional: approximate unit_cost to enable margin simulation
df["unit_cost"] = (df["base_price"] * np.random.uniform(0.55, 0.75, n)).round(2)

df.to_csv("data/raw/synthetic_pricing_data.csv", index=False)
print(" Wrote data/raw/synthetic_pricing_data.csv", df.shape)