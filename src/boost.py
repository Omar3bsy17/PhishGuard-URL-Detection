"""PhishGuard's XGBoost classifier. Source labels stay unchanged in all reports."""

import numpy as np
import xgboost as xgb

DEPTHS = (4, 6, 8, 10)
KEYS = tuple(f"XGB-{depth}" for depth in DEPTHS)
DEFAULT_MODE = "min_cost"
MISS_COST = 10


def parameters(key):
    if key not in KEYS:
        raise ValueError(f"Unknown XGBoost configuration {key!r}")
    return {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "booster": "gbtree",
        "tree_method": "hist",
        "device": "cpu",
        "n_estimators": 350,
        "learning_rate": 0.08,
        "max_depth": int(key.split("-")[1]),
        "min_child_weight": 3,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "reg_alpha": 0.0,
        "random_state": 42,
    }


def fit_model(key, x, y, jobs):
    """Map the dataset's 0 to positive class 1 inside XGBoost exactly once."""
    if set(np.unique(y)) != {0, 1} or jobs < 1:
        raise ValueError("Need both binary labels and a positive worker count")
    model = xgb.XGBClassifier(n_jobs=jobs, **parameters(key))
    return model.fit(x, (np.asarray(y) == 0).astype(np.int8))


def probabilities(model, x):
    """Unrounded phishing scores. Compare in float64 for consistent cutoff ties."""
    if list(model.classes_) != [0, 1]:
        raise ValueError("Expected a binary XGBoost model")
    return model.predict_proba(x)[:, 1].astype(np.float64)
