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

def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURE_COLS].copy()
    y = df[TARGET].copy()

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=SEED)

    cat_features = ["category", "brand"]
    num_features = [c for c in FEATURE_COLS if c not in cat_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", "passthrough", num_features),
        ]
    )

    rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)

    pipe = Pipeline(steps=[("prep", preprocessor), ("model", rf)])
    pipe.fit(X_train, y_train)

    # Get expanded feature names after one-hot encoding
    ohe = pipe.named_steps["prep"].named_transformers_["cat"]
    ohe_names = list(ohe.get_feature_names_out(cat_features))
    feature_names = ohe_names + num_features

    importances = pipe.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi = fi.sort_values("importance", ascending=False)

    out_path = os.path.join(REPORT_DIR, "feature_importance.csv")
    fi.to_csv(out_path, index=False)

    print("Top 15 features by importance:")
    print(fi.head(15).to_string(index=False))
    print(f"\n Saved: {out_path}")

if __name__ == "__main__":
    main()