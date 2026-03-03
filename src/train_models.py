import os
import json
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

DATA_PATH = "data/raw/synthetic_pricing_data.csv"
REPORT_DIR = "reports"
ARTIFACT_DIR = "artifacts"
SEED = 42


def ensure_dirs():
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    return {
        "model": name,
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": rmse(y_test, preds),
        "R2": float(r2_score(y_test, preds)),
    }


def main():
    ensure_dirs()

    df = pd.read_csv(DATA_PATH)

    target = "units_sold"

    feature_cols = [
        "category",
        "brand",
        "base_price",
        "discount_pct",
        "final_price",
        "month",
        "stock_level",
        "unit_cost",
    ]

    X = df[feature_cols].copy()
    y = df[target].copy()

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    # Preprocessing
    cat_features = ["category", "brand"]
    num_features = [c for c in feature_cols if c not in cat_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", "passthrough", num_features),
        ]
    )

    # 1) Baseline model
    baseline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )

    # 2) Linear Regression
    linreg = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", LinearRegression()),
        ]
    )

    # 3) Random Forest
    rf = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    random_state=SEED,
                    n_jobs=-1,
                    max_depth=None,
                ),
            ),
        ]
    )

    models = [
        ("BaselineMean", baseline),
        ("LinearRegression", linreg),
        ("RandomForest", rf),
    ]

    results = []
    trained = {}

    for name, m in models:
        m.fit(X_train, y_train)
        results.append(evaluate_model(name, m, X_test, y_test))
        trained[name] = m
        print(f" Trained {name}")

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_path = os.path.join(REPORT_DIR, "model_metrics.csv")
    results_df.to_csv(results_path, index=False)

    print("\n=== Model Metrics (lower RMSE is better) ===")
    print(results_df.to_string(index=False))
    print(f"\n Saved: {results_path}")

    # Determine best model
    best_model_name = results_df.iloc[0]["model"]
    best_model = trained[best_model_name]

    # Save model artifact
    model_path = os.path.join(ARTIFACT_DIR, "best_model.joblib")
    joblib.dump(best_model, model_path)
    print(f" Saved model: {model_path}")

    # Save run metadata
    meta = {"best_model": best_model_name, "target": target, "features": feature_cols}
    meta_path = os.path.join(REPORT_DIR, "run_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f" Best model: {best_model_name}")
    print(f"Saved: {meta_path}")


if __name__ == "__main__":
    main()