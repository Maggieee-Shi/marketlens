"""Write tidy CSV extracts for the Tableau Public dashboard, plus one README chart.

Run:  python src/export_tableau.py   (after etl_spark.py and segmentation.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tableau"
FIG = ROOT / "outputs" / "figures"


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    f = pd.read_parquet(ROOT / "data/processed/fct_orders.parquet")
    d = f[f.order_status == "delivered"]

    monthly = f.groupby("purchase_month").agg(
        orders=("order_id", "count"),
        customers=("customer_unique_id", "nunique"),
        revenue=("payment_value", "sum"),
    ).join(d.groupby("purchase_month").agg(
        late_rate=("is_late", "mean"),
        negative_review_rate=("is_negative_review", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
    ))
    monthly["aov"] = monthly.revenue / monthly.orders
    monthly.round(4).to_csv(TAB / "monthly_kpis.csv")

    state = d.groupby("customer_state").agg(
        orders=("order_id", "count"),
        revenue=("payment_value", "sum"),
        late_rate=("is_late", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
        negative_review_rate=("is_negative_review", "mean"),
        freight_ratio=("freight_ratio", "mean"),
    )
    state.round(4).to_csv(TAB / "state_fulfillment.csv")

    cat = d.groupby("category").agg(
        orders=("order_id", "count"),
        revenue=("payment_value", "sum"),
        avg_review=("review_score", "mean"),
        late_rate=("is_late", "mean"),
        freight_ratio=("freight_ratio", "mean"),
    ).query("orders >= 100").sort_values("revenue", ascending=False)
    cat.round(4).to_csv(TAB / "category_performance.csv")

    # negative-review rate by how late (or early) the order arrived
    bins = [-1000, -14, -7, -1, 0, 3, 7, 14, 1000]
    labels = [">14d early", "7-14d early", "1-7d early", "0-1d early", "0-3d late",
              "3-7d late", "7-14d late", ">14d late"]
    d = d.assign(lateness=pd.cut(d.days_late, bins=bins, labels=labels))
    lat = d.groupby("lateness", observed=True).agg(
        orders=("order_id", "count"), negative_review_rate=("is_negative_review", "mean"))
    lat.round(4).to_csv(TAB / "lateness_vs_reviews.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#4C78A8"] * 4 + ["#E45756"] * 4
    ax.bar(lat.index.astype(str), lat.negative_review_rate * 100, color=colors)
    ax.set_ylabel("Negative reviews (%)")
    ax.set_title("Share of 1-2 star reviews by delivery timing (delivered orders)")
    ax.tick_params(axis="x", rotation=30)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "lateness_vs_reviews.png", dpi=150)

    print(lat.round(3).to_string())
    print(f"extracts -> {TAB}")


if __name__ == "__main__":
    main()
