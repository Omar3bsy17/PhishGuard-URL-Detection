"""Evaluate the frozen XGBoost model and compare aligned scores from the uploaded ZIP."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .boost import DEFAULT_MODE, MISS_COST, probabilities
from .data import DATA, TEST, checked, inputs, read, sha

POOLS = {
    **{n: (n,) for n in TEST},
    "external": ("august", "confirm"),
    "overall": TEST,
}
LABELS = {
    "xgb_min_cost": "XGBoost · Minimize cost",
    "xgb_high_recall": "XGBoost · Prioritize detection",
    "rf_min_cost": "Submission RF · Minimize cost",
    "rf_high_recall": "Submission RF · Prioritize detection",
    "experimental": "Experimental RF",
    "original": "First RF",
}


def metrics(y, p, t):
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    checked(
        len(y) > 0 and y.shape == p.shape and np.isfinite(p).all(), "Unaligned scores"
    )
    phishing = y == 0
    alert = p >= t
    tp = int((alert & phishing).sum())
    fp = int((alert & ~phishing).sum())
    fn = int((~alert & phishing).sum())
    tn = int((~alert & ~phishing).sum())
    return {
        "rows": len(y),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "recall": tp / max(1, tp + fn),
        "false_alarm_rate": fp / max(1, fp + tn),
        "false_negative_rate": fn / max(1, tp + fn),
        "precision": tp / max(1, tp + fp),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "accuracy": (tp + tn) / len(y),
        "cost": fp + MISS_COST * fn,
        "cost_per_row": (fp + MISS_COST * fn) / len(y),
    }


def describe(name, y, s, t):
    lo, hi = t["high_recall"], t["low_false_alarms"]
    tri = {"split": name, "rows": len(y), "review_from": lo, "alert_from": hi}
    for k, lab in [("phishing", 0), ("legitimate", 1)]:
        a = s[y == lab]
        tri[k + "_low"] = int((a < lo).sum())
        tri[k + "_review"] = int(((a >= lo) & (a < hi)).sum())
        tri[k + "_alert"] = int((a >= hi).sum())
    return tri


def get_scores(out, name):
    with (
        np.load(out / "scores" / f"{name}.npz", allow_pickle=False) as new,
        np.load(DATA / "rf_submission" / f"{name}.npz", allow_pickle=False) as old,
    ):
        checked(
            np.array_equal(new["label"], old["label"]), "Misaligned baseline labels"
        )
        return (
            new["label"],
            new["xgboost"],
            old["submission"],
            old["experimental"],
            old["original"],
        )


def compare_scores(out, thresholds):
    rows, review, paired = [], [], []
    rf_cfg = json.loads((DATA / "rf_submission/selection.json").read_text())
    rf = rf_cfg["thresholds"]
    for name, ns in POOLS.items():
        y, s, r, e, o = [
            np.concatenate(z) for z in zip(*[get_scores(out, n) for n in ns])
        ]
        review.append(describe(name, y, s, thresholds))
        ranking = {}
        current = s >= thresholds[DEFAULT_MODE]
        for key, p, t in [
            ("xgb_min_cost", s, thresholds["min_cost"]),
            ("xgb_high_recall", s, thresholds["high_recall"]),
            ("rf_min_cost", r, rf["min_cost"]),
            ("rf_high_recall", r, rf["high_recall"]),
            ("experimental", e, 0.054),
            ("original", o, 0.20),
        ]:
            if id(p) not in ranking:
                ranking[id(p)] = {
                    "average_precision": average_precision_score(y == 0, p),
                    "roc_auc": roc_auc_score(y == 0, p),
                }
            rows.append(
                dict(
                    split=name,
                    model=key,
                    threshold=t,
                    **metrics(y, p, t),
                    **ranking[id(p)],
                )
            )
            if key != "xgb_min_cost":
                previous = p >= t
                paired.append(
                    {
                        "split": name,
                        "baseline": key,
                        "alerts_removed": int(((y == 1) & previous & ~current).sum()),
                        "new_false_alarms": int(((y == 1) & ~previous & current).sum()),
                        "misses_recovered": int(((y == 0) & ~previous & current).sum()),
                        "new_misses": int(((y == 0) & previous & ~current).sum()),
                    }
                )
    for n, records in [
        ("metrics", rows),
        ("review", review),
        ("paired_errors", paired),
    ]:
        pd.DataFrame(records).to_csv(out / f"{n}.csv", index=False)
    return pd.DataFrame(rows)


def benchmark(out, bundle):
    manifest = out / "selection.json"
    checked(
        sha(manifest) == manifest.with_suffix(".sha256").read_text().strip(),
        "Selection changed",
    )
    cfg = json.loads(manifest.read_text())
    checked(
        cfg == bundle["config"] and bundle["thresholds"] == cfg["thresholds"],
        "Unexpected model or cutoff",
    )
    (out / "scores").mkdir(exist_ok=False)
    for name in TEST:
        print("Testing", name, flush=True)
        d = read(name)
        y = d.label.to_numpy()
        with np.load(DATA / "rf_submission" / f"{name}.npz", allow_pickle=False) as f:
            checked(np.array_equal(y, f["label"]), "Misaligned test labels")
        s = probabilities(bundle["model"], inputs(d, bundle["reference"]))
        checked(
            np.isfinite(s).all() and np.all((0 <= s) & (s <= 1)), "Invalid predictions"
        )
        np.savez_compressed(out / "scores" / f"{name}.npz", label=y, xgboost=s)
    return compare_scores(out, bundle["thresholds"])
