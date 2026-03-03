# Predictive Pricing & Revenue Optimization (ML)

This project builds an end-to-end machine learning pipeline to predict product demand from pricing and operational signals (price, discount, seasonality, inventory) and simulates discount scenarios to estimate revenue and margin impact.

## Business Problem
Pricing decisions affect both demand (units sold) and profitability. The goal is to:
1) predict demand from pricing signals, and  
2) run “what-if” discount scenarios to support data-driven pricing recommendations.

## Data
- Synthetic retail dataset generated via `src/generate_data.py`
- 10,000 rows, with fields such as: category, brand, base_price, discount_pct, final_price, month, stock_level, unit_cost, units_sold

## Approach
- Preprocessing: one-hot encoding for categorical variables, numeric passthrough for continuous features
- Models:
  - Baseline (mean predictor)
  - Linear Regression
  - Random Forest Regressor

## Results (Holdout Test Set)
- Random Forest: RMSE **6.62**, R² **0.967**
- Baseline: RMSE **36.71**
- Forecast error improved by ~**82% RMSE** vs baseline

## Pricing Scenario Simulator
`src/pricing_simulator.py` tests discount levels (0%–30%) for a SKU, predicts units sold, and computes:
- predicted revenue = final_price × predicted_units
- predicted margin = (final_price − unit_cost) × predicted_units

Outputs are saved under `reports/` (CSV + plots).

## How to Run
```bash
# 1) generate data
python src/generate_data.py

# 2) train & evaluate
python src/train_models.py

# 3) run scenario simulation
python src/pricing_simulator.py

# 4) generate plots
python src/plot_scenarios.py

# 5) feature importance
python src/feature_importance.py

## Key Insights
- Final price was the dominant driver of demand (~84% feature importance), confirming strong price elasticity effects.
- Seasonality (month) contributed ~11.7% of variance, indicating cyclical demand trends.
- Brand and category variables had limited marginal impact relative to pricing signals.

## Example Scenario Insight
For a sample SKU (SKU-06252), the simulator showed that 0% discount produced the highest predicted margin ($7,035), while a 5% discount slightly increased revenue but reduced margin ($6,127). This highlights the revenue–margin tradeoff and the value of scenario testing for pricing decisions.