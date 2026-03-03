import glob
import os
import pandas as pd
import matplotlib.pyplot as plt

REPORT_DIR = "reports"

def newest_scenario_csv():
    files = glob.glob(os.path.join(REPORT_DIR, "scenario_results_*.csv"))
    if not files:
        raise FileNotFoundError("No scenario_results_*.csv found. Run pricing_simulator.py first.")
    return max(files, key=os.path.getmtime)

def main():
    path = newest_scenario_csv()
    df = pd.read_csv(path)

    # Plot discount vs predicted revenue
    plt.figure()
    plt.plot(df["discount_pct"], df["pred_revenue"], marker="o")
    plt.xlabel("Discount %")
    plt.ylabel("Predicted Revenue")
    plt.title("Discount vs Predicted Revenue")
    revenue_png = os.path.join(REPORT_DIR, "discount_vs_revenue.png")
    plt.savefig(revenue_png, dpi=200, bbox_inches="tight")
    plt.close()

    # Plot discount vs predicted margin
    plt.figure()
    plt.plot(df["discount_pct"], df["pred_margin"], marker="o")
    plt.xlabel("Discount %")
    plt.ylabel("Predicted Margin")
    plt.title("Discount vs Predicted Margin")
    margin_png = os.path.join(REPORT_DIR, "discount_vs_margin.png")
    plt.savefig(margin_png, dpi=200, bbox_inches="tight")
    plt.close()

    print(f" Saved: {revenue_png}")
    print(f" Saved: {margin_png}")
    print(f" Source scenario file: {path}")

if __name__ == "__main__":
    main()