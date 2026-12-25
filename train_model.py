"""Part 1: payment-likelihood model.

Question: which customers are likely to pay next month, and which are likely to miss?

Data: UCI "Default of Credit Card Clients" (Taiwan, 2005, 30,000 people).
This is public credit-card data, NOT collections data. We use "paid next month"
as a stand-in (proxy) for "will make a payment".

Run:  .venv/bin/python train_model.py
Out:  models/payment_model.joblib, results/model_metrics.json, results/test_scored.csv
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
SEED = 42

# The UCI file uses X1..X23. Give them plain names.
# Months run from September (most recent) back to April 2005.
MONTHS = ["sep", "aug", "jul", "jun", "may", "apr"]
RENAME = {"X1": "credit_limit", "X2": "sex", "X3": "education", "X4": "marriage", "X5": "age", "Y": "missed_next_month"}
for i, m in enumerate(MONTHS):
    RENAME[f"X{6 + i}"] = f"status_{m}"    # -2/-1/0 = up to date, 1..9 = months late
    RENAME[f"X{12 + i}"] = f"bill_{m}"     # amount owed on the statement
    RENAME[f"X{18 + i}"] = f"paid_{m}"     # amount actually paid


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "credit_default_taiwan.csv").rename(columns=RENAME)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """A few simple, explainable features on top of the raw columns."""
    out = df.copy()
    status = out[[f"status_{m}" for m in MONTHS]]
    out["months_late_count"] = (status >= 1).sum(axis=1)          # how many of 6 months were late
    out["worst_lateness"] = status.clip(lower=0).max(axis=1)      # worst number of months behind
    bills = out[[f"bill_{m}" for m in MONTHS]].sum(axis=1)
    paid = out[[f"paid_{m}" for m in MONTHS]].sum(axis=1)
    out["paid_to_bill_ratio"] = np.where(bills > 0, paid / bills.clip(lower=1), 1.0).clip(0, 5)
    out["utilisation"] = (out["bill_sep"] / out["credit_limit"]).clip(-1, 5)  # how full the card is
    return out


# Behaviour only. Sex, marriage and education are left OUT of the model on purpose:
# we do not want the score to depend on who someone is, only on what they did.
FEATURES = (
    ["credit_limit", "age"]
    + [f"status_{m}" for m in MONTHS]
    + [f"bill_{m}" for m in MONTHS]
    + [f"paid_{m}" for m in MONTHS]
    + ["months_late_count", "worst_lateness", "paid_to_bill_ratio", "utilisation"]
)
TARGET = "missed_next_month"


def capture_at(y_true, score, share=0.3):
    """If we only had time to call the riskiest `share` of customers,
    what fraction of all the people who missed would we reach?"""
    n = int(len(score) * share)
    top = np.argsort(-score)[:n]
    return float(y_true[top].sum() / y_true.sum())


def main():
    df = add_features(load())
    X, y = df[FEATURES], df[TARGET].values

    # One fixed 70/30 split. The data has no dates per customer, so a time split is not possible.
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, df.index, test_size=0.3, stratify=y, random_state=SEED
    )

    results = {}

    # Baseline 1: a rule a person could use with no model: "was late in September".
    rule = (X_te["status_sep"] >= 1).astype(float).values
    results["rule_late_last_month"] = {
        "auc": float(roc_auc_score(y_te, rule)),
        "capture_top30": None,
        "note": "1 if the customer was late in September, else 0",
    }

    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED),
    }
    scores = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        p = model.predict_proba(X_te)[:, 1]
        scores[name] = p
        results[name] = {
            "auc": float(roc_auc_score(y_te, p)),
            "brier": float(brier_score_loss(y_te, p)),
            "capture_top30": capture_at(y_te, p, 0.3),
        }

    best = max(models, key=lambda n: results[n]["auc"])
    p_best = scores[best]

    # Calibration: in each tenth of predicted risk, what share really missed?
    deciles = pd.qcut(p_best, 10, labels=False, duplicates="drop")
    calib = (
        pd.DataFrame({"decile": deciles, "predicted": p_best, "actual": y_te})
        .groupby("decile").mean().reset_index().to_dict(orient="records")
    )

    # Assurance check: does the model work equally well for different groups?
    # (These columns were NOT used for training; we only use them to check.)
    test_rows = df.loc[idx_te].copy()
    test_rows["risk"] = p_best
    test_rows["age_band"] = pd.cut(test_rows["age"], [0, 29, 39, 49, 120], labels=["<30", "30-39", "40-49", "50+"])
    test_rows["sex_label"] = test_rows["sex"].map({1: "male", 2: "female"})
    by_group = {}
    for col in ["age_band", "sex_label"]:
        rows = []
        for g, part in test_rows.groupby(col, observed=True):
            rows.append({
                "group": str(g), "n": int(len(part)),
                "actual_miss_rate": float(part[TARGET].mean()),
                "mean_predicted": float(part["risk"].mean()),
                "auc": float(roc_auc_score(part[TARGET], part["risk"])),
            })
        by_group[col] = rows

    summary = {
        "data": "UCI Default of Credit Card Clients (Taiwan, 2005), 30,000 customers",
        "target": "missed payment next month (1) vs paid (0)",
        "base_miss_rate_test": float(y_te.mean()),
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "best_model": best,
        "results": results,
        "calibration_deciles": calib,
        "by_group": by_group,
    }

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    joblib.dump({"model": models[best], "features": FEATURES}, ROOT / "models" / "payment_model.joblib")
    (ROOT / "results" / "model_metrics.json").write_text(json.dumps(summary, indent=2))

    # Save a small scored sample of the test set for the app to show (no training rows).
    keep = ["ID", "credit_limit", "age", "status_sep", "status_aug", "bill_sep", "paid_sep",
            "months_late_count", "worst_lateness", "paid_to_bill_ratio", TARGET]
    test_rows[keep + ["risk"]].sample(500, random_state=SEED).to_csv(ROOT / "results" / "test_scored.csv", index=False)

    print(json.dumps({k: v for k, v in summary.items() if k in ("base_miss_rate_test", "best_model", "results", "by_group")}, indent=2))


if __name__ == "__main__":
    main()
