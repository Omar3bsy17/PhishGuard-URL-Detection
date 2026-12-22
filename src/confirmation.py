"""Supplementary check conditional on the fixed, disjoint frequency reference."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .boost import fit_model, probabilities
from .data import checked
from .evaluate import metrics


def confirmation(x, y, g, key, out, jobs):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=16)
    results = []
    folds = np.zeros(len(y), dtype="int8")
    for i, (train, held) in enumerate(cv.split(x, y, g), 1):
        checked(
            np.intersect1d(g[train], g[held]).size == 0, "A linked group crossed folds"
        )
        folds[held] = i
        print("Full XGBoost check, fold", i, flush=True)
        model = fit_model(key, x.iloc[train], y[train], jobs)
        s = probabilities(model, x.iloc[held])
        f = metrics(y[held], s, 0.5)
        results.append(dict(fold=i, key=key, train=len(train), shared_groups=0, **f))
        pd.DataFrame(results).to_csv(out / "xgboost_confirmation.csv", index=False)
        del model
    checked((folds > 0).all(), "Unscored row")
    np.savez_compressed(out / "confirmation_folds.npz", folds=folds)
    print(
        "XGBoost check",
        pd.DataFrame(results).f1.mean(),
        pd.DataFrame(results).f1.std(ddof=0),
    )
