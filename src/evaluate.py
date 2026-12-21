"""Only call after saving the model and the locked choice of thresholds."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import DATA, TEST, checked, inputs, read, sha
from .selection import probabilities


def metrics(y, p, t):
    # Public data use label 0 for phishing. Rename the mask to make orientation explicit.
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
        "precision": tp / max(1, tp + fp),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "accuracy": (tp + tn) / len(y),
        "cost": fp + 10 * fn,
    }


def describe(name, y, s, t):
    lo = t["high_recall"]
    hi = t["low_false_alarms"]
    tri = {"split": name, "rows": len(y), "review_from": lo, "alert_from": hi}
    for k, lab in [("phishing", 0), ("legitimate", 1)]:
        a = s[y == lab]
        tri[k + "_low"] = int((a < lo).sum())
        tri[k + "_review"] = int(((a >= lo) & (a < hi)).sum())
        tri[k + "_alert"] = int((a >= hi).sum())
    return tri


def compare_scores(out, thresholds, splits=TEST):
    rows = []
    review = []
    paired = []
    for name in [*splits, "external"]:
        ns = ["august", "confirm"] if name == "external" else [name]

        def arrays(n):
            with np.load(out / "scores" / f"{n}.npz", allow_pickle=False) as f:
                return [
                    f[k] for k in ["label", "original", "experimental", "submission"]
                ]

        y, o, e, s = [np.concatenate(z) for z in zip(*[arrays(n) for n in ns])]
        review.append(describe(name, y, s, thresholds))
        for key, p, t in [
            ("original", o, 0.20),
            ("experimental", e, 0.054),
            ("submission", s, thresholds["high_recall"]),
            ("cost_minimum", s, thresholds["min_cost"]),
        ]:
            rows.append(
                dict(
                    split=name,
                    model=key,
                    threshold=t,
                    **metrics(y, p, t),
                    average_precision=average_precision_score(y == 0, p),
                    roc_auc=roc_auc_score(y == 0, p),
                )
            )
        for key, p, t in [("original", o, 0.20), ("experimental", e, 0.054)]:
            a = p >= t
            b = s >= thresholds["high_recall"]
            paired.append(
                {
                    "split": name,
                    "baseline": key,
                    "alerts_removed": int(((y == 1) & a & ~b).sum()),
                    "new_false_alarms": int(((y == 1) & ~a & b).sum()),
                    "misses_recovered": int(((y == 0) & ~a & b).sum()),
                    "new_misses": int(((y == 0) & a & ~b).sum()),
                }
            )
    for n, records in [
        ("metrics", rows),
        ("review", review),
        ("paired_errors", paired),
    ]:
        pd.DataFrame(records).to_csv(out / f"{n}.csv", index=False)
    return pd.DataFrame(rows)


def benchmark(out, b, jobs):
    manifest = out / "selection.json"
    checked(
        sha(manifest) == (out / "selection.sha256").read_text().strip(),
        "Selection changed",
    )
    cfg = json.loads(manifest.read_text())
    checked(
        cfg["selected"] == b["name"] and cfg["thresholds"] == b["thresholds"],
        "Unexpected model",
    )
    m = b["model"]
    m.n_jobs = jobs
    (out / "scores").mkdir(exist_ok=False)
    for name in TEST:
        print("Testing", name, flush=True)
        d = read(name)
        y = d.label.to_numpy()
        with np.load(DATA / "baselines" / f"{name}.npz", allow_pickle=False) as f:
            checked(np.array_equal(y, f["label"]), "Label mismatch")
            o = f["original"]
            e = f["experimental"]
        s = probabilities(m, inputs(d, b["reference"]))
        checked(np.isfinite(s).all(), "Score must be finite")
        if b["name"] == "RF-26-2":
            checked(
                np.allclose(s, e, atol=1e-12, rtol=0),
                "Refit differs from experimental forest",
            )
        np.savez_compressed(
            out / "scores" / f"{name}.npz",
            label=y,
            original=o,
            experimental=e,
            submission=s,
        )
    m.n_jobs = 1
    return compare_scores(out, b["thresholds"])
