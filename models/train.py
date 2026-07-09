"""
models/train.py
Honest, leakage-free validation of the order-flow features.

Protocol
--------
1. **Chronological split** (no shuffling): the first 70% of events are train,
   the next 15% val, the last 15% test. Time only ever flows forward.
2. **Purge / embargo**: the label looks ``horizon`` events ahead, so the last
   ``horizon`` rows of each block are dropped before the next block begins --
   otherwise a train label would peek into the val/test window (boundary
   leakage). Trailing feature windows look *backward*, so the start of each
   block needs no embargo.
3. Fit a ``StandardScaler`` and models on **train only**; report AUC / accuracy
   on val and test against the majority-class baseline.

Models: logistic regression (linear baseline) and gradient-boosted trees
(XGBoost, or sklearn's HistGradientBoosting if XGBoost is unavailable).

Run:
    python models/train.py                       # builds features if needed, then trains
    python models/train.py --horizon 100
    python models/train.py --features data/cache/features_BTCUSDT_2024-01-15_H50.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from features.build import FEATURE_COLUMNS, build_features  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

try:
    from xgboost import XGBClassifier
    _HAVE_XGB = True
except Exception:  # pragma: no cover
    _HAVE_XGB = False


# --------------------------------------------------------------------------- #
def chrono_split(df: pd.DataFrame, train_frac=0.70, val_frac=0.15, embargo=50):
    """Chronological train/val/test split with a purge gap of ``embargo`` rows
    dropped at the end of the train and val blocks."""
    n = len(df)
    i_tr = int(n * train_frac)
    i_va = int(n * (train_frac + val_frac))
    train = df.iloc[: max(0, i_tr - embargo)]
    val = df.iloc[i_tr : max(i_tr, i_va - embargo)]
    test = df.iloc[i_va:]
    return train, val, test


def _auc(y, score):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def _evaluate(name, y, proba, threshold=0.5) -> dict:
    from sklearn.metrics import accuracy_score
    pred = (proba >= threshold).astype(int)
    majority = max(y.mean(), 1 - y.mean())  # accuracy of always guessing the bigger class
    return {
        "model": name,
        "auc": round(_auc(y, proba), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "majority_baseline_acc": round(float(majority), 4),
        "n": int(len(y)),
        "pct_up": round(float(y.mean()), 4),
    }


def train(feats: pd.DataFrame, horizon: int) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    train_df, val_df, test_df = chrono_split(feats, embargo=horizon)
    X_tr, y_tr = train_df[FEATURE_COLUMNS].to_numpy(), train_df["label"].to_numpy()
    X_va, y_va = val_df[FEATURE_COLUMNS].to_numpy(), val_df["label"].to_numpy()
    X_te, y_te = test_df[FEATURE_COLUMNS].to_numpy(), test_df["label"].to_numpy()

    print(f"split (rows): train={len(y_tr):,}  val={len(y_va):,}  test={len(y_te):,}  "
          f"(embargo={horizon})")

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_va_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_va), scaler.transform(X_te)

    results = {"horizon": horizon, "features": FEATURE_COLUMNS, "val": [], "test": []}

    # -- linear baseline ----------------------------------------------------
    logit = LogisticRegression(max_iter=2000, C=1.0)
    logit.fit(X_tr_s, y_tr)
    results["val"].append(_evaluate("logistic", y_va, logit.predict_proba(X_va_s)[:, 1]))
    results["test"].append(_evaluate("logistic", y_te, logit.predict_proba(X_te_s)[:, 1]))
    results["logistic_coef"] = dict(sorted(
        zip(FEATURE_COLUMNS, np.round(logit.coef_[0], 4)),
        key=lambda kv: abs(kv[1]), reverse=True))

    # -- gradient-boosted trees --------------------------------------------
    if _HAVE_XGB:
        gbm = XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            eval_metric="auc", early_stopping_rounds=30,
            n_jobs=-1, random_state=0, tree_method="hist",
        )
        gbm.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        gbm_name = "xgboost"
        importances = gbm.feature_importances_
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        gbm = HistGradientBoostingClassifier(max_iter=400, max_depth=5,
                                             learning_rate=0.05, random_state=0)
        gbm.fit(X_tr, y_tr)
        gbm_name = "hist_gbm"
        from sklearn.inspection import permutation_importance
        importances = permutation_importance(
            gbm, X_va, y_va, n_repeats=3, random_state=0).importances_mean

    results["val"].append(_evaluate(gbm_name, y_va, gbm.predict_proba(X_va)[:, 1]))
    results["test"].append(_evaluate(gbm_name, y_te, gbm.predict_proba(X_te)[:, 1]))
    results["gbm_name"] = gbm_name
    results["feature_importance"] = dict(sorted(
        zip(FEATURE_COLUMNS, np.round(importances.astype(float), 5)),
        key=lambda kv: kv[1], reverse=True))

    _save_importance_chart(results["feature_importance"], gbm_name, horizon)
    return results


def _save_importance_chart(importance: dict, model_name: str, horizon: int):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORTS.mkdir(exist_ok=True)
    items = list(importance.items())[::-1]
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names, vals, color="#4C78A8")
    ax.set_title(f"Feature importance ({model_name}, H={horizon})")
    ax.set_xlabel("importance")
    fig.tight_layout()
    path = REPORTS / f"feature_importance_H{horizon}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("saved chart:", path)


def _print_table(results: dict):
    def fmt(rows, split):
        print(f"\n== {split.upper()} ==")
        print(f"{'model':<12}{'AUC':>8}{'acc':>8}{'majority':>10}{'%up':>8}{'n':>12}")
        for r in rows:
            print(f"{r['model']:<12}{r['auc']:>8.4f}{r['accuracy']:>8.4f}"
                  f"{r['majority_baseline_acc']:>10.4f}{r['pct_up']:>8.4f}{r['n']:>12,}")
    fmt(results["val"], "validation")
    fmt(results["test"], "test")
    print("\nGBM feature importance (top 6):")
    for k, v in list(results["feature_importance"].items())[:6]:
        print(f"  {k:<22}{v}")


def _load_or_build(args) -> pd.DataFrame:
    if args.features and Path(args.features).exists():
        print("loading features:", args.features)
        return pd.read_parquet(args.features)
    from data.loader import load_day
    print(f"building features for {args.symbol} {args.date} "
          f"(cap={args.cap:,} book updates, H={args.horizon}) ...")
    book, trades = load_day(args.symbol, args.date, book_max_rows=args.cap)
    feats = build_features(book, trades, horizon=args.horizon)
    if args.features:
        Path(args.features).parent.mkdir(parents=True, exist_ok=True)
        feats.to_parquet(args.features, index=False)
    return feats


def main():
    ap = argparse.ArgumentParser(description="Train order-flow direction models (leakage-free).")
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--date", default="2024-01-15")
    ap.add_argument("--cap", type=int, default=3_000_000, help="max book updates to load")
    ap.add_argument("--horizon", type=int, default=50, help="label look-ahead in book updates")
    ap.add_argument("--features", default="", help="path to a prebuilt features parquet")
    args = ap.parse_args()
    if not args.features:
        args.features = str(ROOT / "data" / "cache" /
                            f"features_{args.symbol}_{args.date}_H{args.horizon}.parquet")

    feats = _load_or_build(args)
    print(f"features: {len(feats):,} rows, {len(FEATURE_COLUMNS)} columns, "
          f"label %up={feats['label'].mean():.4f}")
    results = train(feats, args.horizon)
    _print_table(results)

    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"metrics_H{args.horizon}.json"
    out.write_text(json.dumps(results, indent=2))
    print("\nsaved metrics:", out)


if __name__ == "__main__":
    main()
