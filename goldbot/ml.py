"""Machine-learning signal filter (meta-labeling).

The rule strategies propose trades. The model answers one question for each:
"Will this trade end in profit (after costs) with our SL/TP1/TP2 management?"
It outputs a probability; only trades above a tuned threshold are sent.
Models compared: Logistic Regression (baseline), Random Forest,
Histogram Gradient Boosting (LightGBM-style) and XGBoost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .features import FEATURES


def make_model(name: str):
    if name == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
    if name == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=50,
                                                    n_jobs=-1, random_state=7))
    if name == "hist_gbm":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_depth=4, min_samples_leaf=80,
                                              l2_regularization=1.0, random_state=7)
    if name == "xgboost":
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=20, reg_lambda=2.0, eval_metric="logloss", n_jobs=4, random_state=7)
    raise ValueError(name)


MODEL_NAMES = ["logreg", "random_forest", "hist_gbm", "xgboost"]


def walk_forward(data: pd.DataFrame, model_name: str, first_test_year: int, last_test_year: int) -> pd.Series:
    """Expanding-window walk-forward: train on all years < Y, predict year Y."""
    preds = pd.Series(np.nan, index=data.index)
    years = data.index.year
    for y in range(first_test_year, last_test_year + 1):
        tr, te = years < y, years == y
        if te.sum() == 0 or tr.sum() < 500:
            continue
        m = make_model(model_name)
        m.fit(data.loc[tr, FEATURES], data.loc[tr, "y"])
        preds[te] = m.predict_proba(data.loc[te, FEATURES])[:, 1]
    return preds


def classification_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    if len(np.unique(y)) < 2:
        return {}
    return {
        "n": int(len(y)),
        "base_rate": round(float(y.mean()), 4),
        "auc": round(float(roc_auc_score(y, p)), 4),
        "log_loss": round(float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "accuracy@0.5": round(float(accuracy_score(y, p >= 0.5)), 4),
        "precision@thr": round(float(precision_score(y, p >= thr, zero_division=0)), 4),
        "selected@thr": int((p >= thr).sum()),
    }


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 8) -> list[dict]:
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    if len(p) < bins * 10:
        return []
    q = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, len(q) - 2)
    rows = []
    for b in range(len(q) - 1):
        m = idx == b
        if m.sum():
            rows.append({"p_from": round(float(q[b]), 3), "p_to": round(float(q[b + 1]), 3), "n": int(m.sum()),
                         "predicted": round(float(p[m].mean()), 3), "actual_win_rate": round(float(y[m].mean()), 3)})
    return rows


def fit_calibrator(y: np.ndarray, p: np.ndarray) -> IsotonicRegression:
    ok = ~np.isnan(p)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p[ok], y[ok])
    return iso


def feature_importance(model, X: pd.DataFrame, y: pd.Series) -> list[dict]:
    from sklearn.inspection import permutation_importance

    pos = np.random.default_rng(7).choice(len(X), size=min(len(X), 6000), replace=False)
    sample = X.iloc[pos]
    ys = y.iloc[pos]
    r = permutation_importance(model, sample, ys, n_repeats=5, random_state=7, scoring="roc_auc", n_jobs=1)
    imp = sorted(zip(X.columns, r.importances_mean), key=lambda t: -t[1])
    return [{"feature": f, "importance": round(float(v), 5)} for f, v in imp]
