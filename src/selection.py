"""Lock XGBoost depth on training CV, then select policy thresholds on validation alone."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .boost import DEFAULT_MODE, KEYS, MISS_COST, parameters, probabilities
from .data import DATA, VALID, checked, sha
from .predict import FEATURES

GRID = np.arange(1001, dtype=np.float64) / 1000


def choose_key(out):
    scores = pd.read_csv(out / "grid.csv", float_precision="round_trip")
    candidates = scores[scores.model.eq("XGBoost")].copy()
    checked(
        set(candidates.key) == set(KEYS) and len(candidates) == len(KEYS),
        "Incomplete booster search",
    )
    candidates["depth"] = candidates.key.map(lambda k: parameters(k)["max_depth"])
    return (
        candidates.sort_values(["cv_mean", "depth"], ascending=[False, True])
        .iloc[0]
        .key
    )


def validation_limits():
    # Preserves the optional high-recall rule in the uploaded submission.
    original = json.loads((DATA / "rf_submission/selection.json").read_text())
    return original["validation_fn_limits"]


def costs(key, samples, limits):
    checked(set(samples) == set(VALID), "Expected the three validation batches only")
    records = []
    for n in VALID:
        y, p = samples[n]
        y, p = np.asarray(y), np.asarray(p, dtype=np.float64)
        checked(
            y.shape == p.shape
            and y.ndim == 1
            and set(np.unique(y)) == {0, 1}
            and np.isfinite(p).all()
            and np.all((0 <= p) & (p <= 1)),
            "Invalid validation scores",
        )
        pos = y == 0
        # score == threshold is an alert in both this sweep and the live application.
        fn = np.searchsorted(np.sort(p[pos]), GRID, side="left")
        fp = (~pos).sum() - np.searchsorted(np.sort(p[~pos]), GRID, side="left")
        tp = pos.sum() - fn
        cost = fp + MISS_COST * fn
        records.append(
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
                    "cost": cost,
                    "cost_per_row": cost / len(y),
                    "eligible": fn <= limits[n],
                }
            )
        )
    detail = pd.concat(records, ignore_index=True)
    mean = detail.groupby("cutoff", as_index=False).agg(
        cost=("cost_per_row", "mean"),
        worst_fpr=("fpr", "max"),
        eligible=("eligible", "all"),
        misses=("fn", "sum"),
    )
    ranked = mean.sort_values(["cost", "misses", "cutoff"])
    best = ranked.iloc[0]
    high = ranked[ranked.eligible].iloc[0]
    hi_candidates = mean[(mean.worst_fpr <= 0.05) & (mean.cutoff > high.cutoff)]
    checked(
        len(hi_candidates) > 0, "No usable upper review cutoff on this validation grid"
    )
    thresholds = {
        "min_cost": float(best.cutoff),
        "high_recall": float(high.cutoff),
        "low_false_alarms": float(hi_candidates.cutoff.min()),
    }
    return detail, thresholds, float(best.cost)


def save_model(folder, model, ref):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.save_model(folder / "xgboost.ubj")
    raw = json.dumps(
        ref, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    (folder / "reference.json.gz").write_bytes(
        gzip.compress(raw, compresslevel=6, mtime=0)
    )
    return {f: sha(folder / f) for f in ("xgboost.ubj", "reference.json.gz")}


def lock(out, key, model, ref, valid, jobs):
    """No test inputs. The on-disk selection record must exist before benchmark()."""
    checked(set(valid) == set(VALID), "Incorrect validation inputs")
    checked(choose_key(out) == key, "Model does not match CV results")
    samples = {}
    score_dir = out / "validation_scores"
    score_dir.mkdir(exist_ok=True)
    for name in VALID:
        y, x = valid[name]
        p = probabilities(model, x)
        samples[name] = (y, p)
        np.savez_compressed(score_dir / f"{name}.npz", label=y, xgboost=p)
    limits = validation_limits()
    curve, thresholds, best_cost = costs(key, samples, limits)
    curve.to_csv(out / "validation_thresholds.csv", index=False)
    digests = save_model(out.parent / "models", model, ref)
    cfg = {
        "selected": key,
        "default_mode": DEFAULT_MODE,
        "thresholds": thresholds,
        "validation_cost": best_cost,
        "validation_fn_limits": limits,
        "threshold_step": 0.001,
        "validation_sets": list(VALID),
        "cost_ratio": MISS_COST,
        "aggregation": "mean per URL cost, equal weight per validation split",
        "model_family": "XGBoost",
        "xgboost_version": xgb.__version__,
        "source_phishing_label": 0,
        "booster_phishing_label": 1,
        "features": len(FEATURES),
        "feature_order": FEATURES,
        "trees": model.get_booster().num_boosted_rounds(),
        "params": parameters(key),
        "fit_jobs": jobs,
        "sha256": digests,
    }
    manifest = out / "selection.json"
    manifest.write_bytes((json.dumps(cfg, indent=2) + "\n").encode("utf-8"))
    manifest.with_suffix(".sha256").write_text(sha(manifest) + "\n", encoding="utf-8")
    print("Locked", key, thresholds, "mean validation cost", best_cost, flush=True)
    return cfg
