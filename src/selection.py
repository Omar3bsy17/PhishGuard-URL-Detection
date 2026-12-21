"""Choose among forests using training CV and three validation sets only."""

import json

import joblib
import numpy as np
import pandas as pd

from .compare import grid
from .data import VALID, checked, sha
from .predict import FEATURES

BASE = "RF-26-2"
GRID = np.arange(1001) / 1000


def probabilities(m, x):
    return m.predict_proba(x)[:, list(m.classes_).index(0)]


def fit_model(key, x, y, jobs):
    config = next(
        m for family, k, m in grid(jobs) if k == key and family == "Random Forest"
    )
    config.set_params(max_samples=min(len(y), 300000))
    return config.fit(x, y)


def costs(key, samples, limits):
    output = []
    for n, (y, p) in samples.items():
        pos = y == 0
        fn = np.searchsorted(np.sort(p[pos]), GRID, side="left")
        fp = (~pos).sum() - np.searchsorted(np.sort(p[~pos]), GRID, side="left")
        tp = pos.sum() - fn
        output.append(
            pd.DataFrame(
                {
                    "key": key,
                    "split": n,
                    "cutoff": GRID,
                    "fp": fp,
                    "fn": fn,
                    "recall": tp / pos.sum(),
                    "fpr": fp / (~pos).sum(),
                    "f1": 2 * tp / (2 * tp + fn + fp),
                    "cost": fp + 10 * fn,
                    "cost_per_row": (fp + 10 * fn) / len(y),
                    "eligible": fn <= limits[n],
                }
            )
        )
    d = pd.concat(output, ignore_index=True)
    z = d.groupby("cutoff", as_index=False).agg(
        cost=("cost_per_row", "mean"),
        worst_fpr=("fpr", "max"),
        eligible=("eligible", "all"),
        misses=("fn", "sum"),
    )
    ranked = z.sort_values(["cost", "misses", "cutoff"])
    best = ranked[ranked.eligible].iloc[0]
    upper = z[z.worst_fpr <= 0.05]
    return d, {
        "key": key,
        "high_recall": float(best.cutoff),
        "validation_cost": float(best.cost),
        "min_cost": float(ranked.iloc[0].cutoff),
        "minimum_cost": float(ranked.iloc[0].cost),
        "low_false_alarms": float(upper.cutoff.min()) if len(upper) else 1.0,
    }


def shortlist(out):
    scores = pd.read_csv(out / "grid.csv")
    rf = scores[
        (scores.model == "Random Forest") & (~scores.key.isin([BASE, "RF-26-2-100"]))
    ]
    return [BASE, *rf.key.iloc[:2]]


def select(out, work, ref, train, y, valid, jobs):
    """No test features or scores accepted. The baseline is fitted from scratch too."""
    checked(tuple(valid) == VALID, "Validation boundaries changed")
    choices = []
    all_rows = []
    limits = {}
    for key in shortlist(out):
        print("Refitting", key, flush=True)
        m = fit_model(key, train, y, jobs)
        scores = {
            name: (actual, probabilities(m, x)) for name, (actual, x) in valid.items()
        }
        if key == BASE:
            limits = {
                k: int(((v == 0) & (s < 0.054)).sum()) for k, (v, s) in scores.items()
            }
        frame, settings = costs(key, scores, limits)
        choices.append(settings)
        all_rows.append(frame)
        print(settings, flush=True)
        m.n_jobs = 1
        joblib.dump(m, work / (key + ".joblib"))
        del m
    scores = pd.concat(all_rows, ignore_index=True)
    scores.to_csv(out / "validation_thresholds.csv", index=False, float_format="%.12g")
    pd.DataFrame(choices).to_csv(out / "shortlist.csv", index=False)
    winner = min(choices, key=lambda r: r["validation_cost"])
    threshold = {k: winner[k] for k in ("high_recall", "min_cost", "low_false_alarms")}
    picked = winner["key"]
    m = joblib.load(work / (picked + ".joblib"))
    cfg = {
        "selected": picked,
        "thresholds": threshold,
        "validation_fn_limits": limits,
        "validation_cost": winner["validation_cost"],
        "features": len(FEATURES),
        "trees": len(m.estimators_),
        "params": m.get_params(),
        "cost_ratio": 10,
        "phishing_label": 0,
    }
    manifest = out / "selection.json"
    manifest.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "selection.sha256").write_text(sha(manifest) + "\n", encoding="utf-8")
    print("Locked", picked, threshold, flush=True)
    return {
        "model": m,
        "reference": ref,
        "features": FEATURES,
        "name": picked,
        "thresholds": threshold,
    }
