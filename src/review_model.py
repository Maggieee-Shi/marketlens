"""Does late delivery drive negative reviews? Hypothesis test + predictive model.

1. Hypothesis test: negative-review rate (score <= 2) for late vs on-time orders
   (two-proportion z-test, bootstrap CI for the difference, Mann-Whitney U on scores).
2. Predictive model: flag orders likely to get a negative review from fulfillment,
   price and payment signals. Out-of-time split (train on earlier months, test on
   later ones) so the evaluation mirrors how the model would be used.

Run:  python src/review_model.py
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
SEED = 42
SPLIT_DATE = "2018-04-01"

NUMERIC = ["days_late", "delivery_days", "promised_days", "freight_ratio", "item_value",
           "n_items", "n_sellers", "installments", "total_weight_g", "same_state"]
CATEGORICAL = ["payment_type", "category", "customer_state"]


def load() -> pd.DataFrame:
    fct = pd.read_parquet(ROOT / "data/processed/fct_orders.parquet")
    d = fct[(fct.order_status == "delivered")].dropna(subset=["review_score", "days_late", "item_value"])
    d = d.copy()
    d[NUMERIC] = d[NUMERIC].fillna(0)
    d[CATEGORICAL] = d[CATEGORICAL].fillna("unknown").astype(str)
    return d


def hypothesis_test(d: pd.DataFrame) -> dict:
    late, ontime = d[d.is_late == 1], d[d.is_late == 0]
    p1, p0 = late.is_negative_review.mean(), ontime.is_negative_review.mean()
    n1, n0 = len(late), len(ontime)
    pooled = (late.is_negative_review.sum() + ontime.is_negative_review.sum()) / (n1 + n0)
    z = (p1 - p0) / np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    p_value = 2 * stats.norm.sf(abs(z))

    rng = np.random.default_rng(SEED)
    a, b = late.is_negative_review.to_numpy(), ontime.is_negative_review.to_numpy()
    boots = [rng.choice(a, n1).mean() - rng.choice(b, n0).mean() for _ in range(2000)]
    ci = np.percentile(boots, [2.5, 97.5])

    mw = stats.mannwhitneyu(late.review_score, ontime.review_score, alternative="less")
    return {
        "n_late": n1, "n_ontime": n0,
        "neg_rate_late": round(p1, 4), "neg_rate_ontime": round(p0, 4),
        "lift_x": round(p1 / p0, 2),
        "diff_pp": round((p1 - p0) * 100, 1),
        "diff_ci95_pp": [round(ci[0] * 100, 1), round(ci[1] * 100, 1)],
        "z": round(z, 1), "p_value": float(p_value),
        "mean_score_late": round(late.review_score.mean(), 2),
        "mean_score_ontime": round(ontime.review_score.mean(), 2),
        "mann_whitney_p": float(mw.pvalue),
    }


def model(d: pd.DataFrame) -> dict:
    train, test = d[d.purchase_ts < SPLIT_DATE], d[d.purchase_ts >= SPLIT_DATE]
    X_cols = NUMERIC + CATEGORICAL
    y_tr, y_te = train.is_negative_review, test.is_negative_review

    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200), CATEGORICAL),
    ])
    baseline = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])

    gbm_pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=200, sparse_output=False), CATEGORICAL),
    ])
    gbm = Pipeline([("pre", gbm_pre), ("clf", HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=SEED))])

    results = {"train_rows": len(train), "test_rows": len(test),
               "test_base_rate": round(y_te.mean(), 4), "split_date": SPLIT_DATE}
    for name, pipe in [("logistic_regression", baseline), ("gradient_boosting", gbm)]:
        pipe.fit(train[X_cols], y_tr)
        p = pipe.predict_proba(test[X_cols])[:, 1]
        # precision/recall when the top 10% riskiest orders are flagged for proactive outreach
        top = p >= np.quantile(p, 0.9)
        results[name] = {
            "roc_auc": round(roc_auc_score(y_te, p), 3),
            "pr_auc": round(average_precision_score(y_te, p), 3),
            "precision_at_top10pct": round(precision_score(y_te, top), 3),
            "recall_at_top10pct": round(recall_score(y_te, top), 3),
        }
        if name == "gradient_boosting":
            sample = test.sample(8000, random_state=SEED)
            imp = permutation_importance(pipe, sample[X_cols], sample.is_negative_review,
                                         scoring="roc_auc", n_repeats=5, random_state=SEED)
            results["feature_importance_auc_drop"] = dict(sorted(
                {c: round(v, 4) for c, v in zip(X_cols, imp.importances_mean)}.items(),
                key=lambda kv: -kv[1]))
    return results


def main() -> None:
    d = load()
    out = {"hypothesis_test": hypothesis_test(d), "model": model(d)}
    OUT.mkdir(exist_ok=True)
    (OUT / "review_model_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
