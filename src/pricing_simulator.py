import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

DATA_PATH = "data/raw/synthetic_pricing_data.csv"
REPORT_DIR = "reports"
SEED = 42

FEATURE_COLS = [
    "category",
    "brand",
    "base_price",
    "discount_pct",
    "final_price",
    "month",
    "stock_level",
    "unit_cost",
]

TARGET = "units_sold"

def train_best_model(df: pd.DataFrame) -> Pipeline:
    X = df[FEATURE_COLS].copy()
    y = df[TARGET].copy()

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    cat_features = ["category", "brand"]
    num_features = [c for c in FEATURE_COLS if c not in cat_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", "passthrough", num_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=SEED,
        n_jobs=-1
    )

    pipe = Pipeline(steps=[("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    return pipe

def simulate_discounts(pipe: Pipeline, sku_row: pd.Series, discounts=None) -> pd.DataFrame:
    if discounts is None:
        discounts = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    base_price = float(sku_row["base_price"])
    unit_cost = float(sku_row["unit_cost"])

    rows = []
    for d in discounts:
        final_price = base_price * (1 - d)

        candidate = sku_row.copy()
        candidate["discount_pct"] = d
        candidate["final_price"] = final_price

        X_candidate = pd.DataFrame([candidate[FEATURE_COLS]])
        pred_units = float(pipe.predict(X_candidate)[0])

        revenue = final_price * pred_units
        margin = (final_price - unit_cost) * pred_units

        rows.append({
            "discount_pct": d,
            "final_price": round(final_price, 2),
            "pred_units_sold": round(pred_units, 2),
            "pred_revenue": round(revenue, 2),
            "pred_margin": round(margin, 2),
        })

    out = pd.DataFrame(rows)
    out["margin_pct"] = (out["pred_margin"] / out["pred_revenue"]).replace([np.inf, -np.inf], np.nan)
    out["margin_pct"] = out["margin_pct"].round(4)
    return out.sort_values(by="pred_margin", ascending=False)

def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    # pick a SKU to demo (you can change this later)
    demo_sku = df.sample(1, random_state=SEED).iloc[0]
    sku_value = demo_sku["sku"]

    pipe = train_best_model(df)
    results = simulate_discounts(pipe, demo_sku)

    out_path = os.path.join(REPORT_DIR, f"scenario_results_{sku_value}.csv")
    results.to_csv(out_path, index=False)

    print(f"\nSKU: {sku_value}")
    print("Top 5 discount scenarios by predicted margin:")
    print(results.head(5).to_string(index=False))
    print(f"\n📄 Saved: {out_path}")

if __name__ == "__main__":
    main()