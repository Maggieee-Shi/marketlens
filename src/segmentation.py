"""Customer segmentation: RFM features + k-means, k chosen by silhouette score.

Run:  python src/segmentation.py
Writes outputs/segments.csv (one row per customer) and
       outputs/tableau/segment_summary.csv (one row per segment).
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 42


def rfm_table(fct: pd.DataFrame) -> pd.DataFrame:
    d = fct[fct.order_status == "delivered"].dropna(subset=["payment_value"])
    snapshot = d.purchase_ts.max() + pd.Timedelta(days=1)
    rfm = d.groupby("customer_unique_id").agg(
        recency_days=("purchase_ts", lambda s: (snapshot - s.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("payment_value", "sum"),
        avg_review=("review_score", "mean"),
        late_share=("is_late", "mean"),
    )
    return rfm


def name_segment(row, ref) -> str:
    """Label a cluster from its centroid: repeat vs one-time, recency, spend tier."""
    if row.frequency >= 1.5:
        return "Repeat buyers"
    when = "Recent" if row.recency_days < ref["recency_median"] else "Lapsed"
    if row.monetary >= ref["spend_p67"]:
        tier = "high-value"
    elif row.monetary <= ref["spend_p33"]:
        tier = "low-value"
    else:
        tier = "mid-value"
    return f"{when} {tier} one-time buyers"


def main() -> None:
    fct = pd.read_parquet(ROOT / "data/processed/fct_orders.parquet")
    rfm = rfm_table(fct)

    # log-transform the heavy-tailed monetary/frequency columns before scaling
    X = np.column_stack([
        rfm.recency_days,
        np.log1p(rfm.frequency),
        np.log1p(rfm.monetary),
    ])
    Xs = StandardScaler().fit_transform(X)

    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(Xs), size=min(20000, len(Xs)), replace=False)
    scores = {}
    for k in range(3, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        scores[k] = silhouette_score(Xs[sample], km.labels_[sample])
    best_k = max(scores, key=scores.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(Xs)
    rfm["cluster"] = km.labels_

    prof = rfm.groupby("cluster").agg(
        customers=("frequency", "size"),
        recency_days=("recency_days", "mean"),
        frequency=("frequency", "mean"),
        monetary=("monetary", "mean"),
        avg_review=("avg_review", "mean"),
        late_share=("late_share", "mean"),
    )
    ref = {
        "recency_median": rfm.recency_days.median(),
        "spend_p33": rfm.monetary.quantile(0.33),
        "spend_p67": rfm.monetary.quantile(0.67),
    }
    prof["segment"] = prof.apply(name_segment, axis=1, ref=ref)
    prof["share_of_customers"] = prof.customers / prof.customers.sum()
    prof["share_of_revenue"] = (prof.customers * prof.monetary) / (prof.customers * prof.monetary).sum()
    rfm = rfm.join(prof["segment"], on="cluster")

    (OUT / "tableau").mkdir(parents=True, exist_ok=True)
    rfm.reset_index().to_csv(OUT / "segments.csv", index=False)
    summary = prof.reset_index().round(3).sort_values("share_of_revenue", ascending=False)
    summary.to_csv(OUT / "tableau/segment_summary.csv", index=False)

    result = {
        "customers": int(len(rfm)),
        "silhouette_by_k": {k: round(v, 3) for k, v in scores.items()},
        "best_k": best_k,
        "segments": summary.to_dict(orient="records"),
    }
    (OUT / "segmentation_results.json").write_text(json.dumps(result, indent=2, default=float))
    print(f"customers={len(rfm):,}  best k={best_k}  silhouette={scores[best_k]:.3f}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
