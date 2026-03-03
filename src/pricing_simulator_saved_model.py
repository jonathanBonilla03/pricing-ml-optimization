import os
import pandas as pd
import numpy as np
import joblib

DATA_PATH = "data/raw/synthetic_pricing_data.csv"
MODEL_PATH = "artifacts/best_model.joblib"
REPORT_DIR = "reports"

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

def simulate_discounts(model, sku_row, discounts=None):
    if discounts is None:
        discounts = [0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    base_price = float(sku_row["base_price"])
    unit_cost = float(sku_row["unit_cost"])

    results = []

    for d in discounts:
        final_price = base_price * (1 - d)

        candidate = sku_row.copy()
        candidate["discount_pct"] = d
        candidate["final_price"] = final_price

        X_candidate = pd.DataFrame([candidate[FEATURE_COLS]])
        pred_units = float(model.predict(X_candidate)[0])

        revenue = final_price * pred_units
        margin = (final_price - unit_cost) * pred_units

        results.append({
            "discount_pct": d,
            "final_price": round(final_price, 2),
            "pred_units_sold": round(pred_units, 2),
            "pred_revenue": round(revenue, 2),
            "pred_margin": round(margin, 2),
        })

    df = pd.DataFrame(results)
    df = df.sort_values("pred_margin", ascending=False)
    return df


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run train_models.py first.")

    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    # randomly pick one SKU to simulate
    demo_row = df.sample(1, random_state=42).iloc[0]
    sku = demo_row["sku"]

    results = simulate_discounts(model, demo_row)

    out_path = os.path.join(REPORT_DIR, f"scenario_results_{sku}.csv")
    results.to_csv(out_path, index=False)

    print(f"\nSKU: {sku}")
    print("Top discount scenarios by predicted margin:")
    print(results.head(5).to_string(index=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()