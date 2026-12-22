"""Audit the selection, baseline alignment and reported scores without retraining."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.boost import DEFAULT_MODE, KEYS, probabilities
from src.compare import summarize
from src.data import DATA, ROOT, TEST, VALID, audit, checked, inputs, read
from src.evaluate import LABELS, POOLS, compare_scores
from src.predict import load_bundle
from src.selection import choose_key, costs, validation_limits
from src.train import validate_files


def same_csv(a, b):
    pd.testing.assert_frame_equal(pd.read_csv(a), pd.read_csv(b), atol=1e-10, rtol=1e-9)


def verify(root=ROOT, rescore=False):
    validate_files()
    b = load_bundle(root)
    r = root / "results"
    cfg = b["config"]
    checked(cfg["default_mode"] == DEFAULT_MODE == "min_cost", "Unexpected default")
    for name, count in [("overlap", 45), ("fold_overlap", 10), ("ref_overlap", 1)]:
        d = pd.read_csv(r / f"{name}.csv")
        checked(
            len(d) == count
            and (d[["URL", "host", "domain", "vector"]] == 0).all().all(),
            "Data overlap",
        )
    same_csv(r / "folds.csv", DATA / "rf_submission/folds.csv")
    folds = pd.read_csv(r / "fold_scores.csv", float_precision="round_trip")
    checked(
        folds.groupby("key").fold.nunique().eq(5).all()
        and set(folds[folds.family == "XGBoost"].key) == set(KEYS),
        "Incomplete grouped CV",
    )
    checked(choose_key(r) == cfg["selected"], "CV choice")
    validation = {}
    for name in (*VALID, *TEST):
        data = read(name)
        directory = "validation_scores" if name in VALID else "scores"
        with np.load(r / directory / f"{name}.npz", allow_pickle=False) as z:
            y, p = z["label"], z["xgboost"]
        checked(
            np.array_equal(y, data.label.to_numpy()) and y.shape == p.shape,
            "Labels or score count changed",
        )
        checked(np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1, "Invalid score")
        if name in VALID:
            validation[name] = (y, p)
        else:
            with (
                np.load(DATA / "baselines" / f"{name}.npz", allow_pickle=False) as past,
                np.load(
                    DATA / "rf_submission" / f"{name}.npz", allow_pickle=False
                ) as rf,
            ):
                checked(
                    np.array_equal(y, rf["label"])
                    and all(
                        np.array_equal(rf[k], past[k])
                        for k in ("original", "experimental", "label")
                    ),
                    "Submission baseline records changed",
                )
        if rescore:
            print("Recomputing", name, flush=True)
            actual = probabilities(b["model"], inputs(data, b["reference"]))
            np.testing.assert_array_equal(actual, p)
    curve, t, objective = costs(cfg["selected"], validation, validation_limits())
    checked(
        len(curve) == 3 * 1001
        and t == cfg["thresholds"]
        and abs(objective - cfg["validation_cost"]) < 1e-12,
        "Validation optimum changed",
    )

    # Recompute the optimum independently by applying every candidate rule to raw scores.
    def independent_optimum():
        grid = np.arange(1001, dtype=float) / 1000
        objective = np.zeros(len(grid))
        missing = np.zeros(len(grid), dtype=int)
        for y, p in validation.values():
            p0, p1 = p[y == 0], p[y == 1]
            fn = np.array([np.count_nonzero(p0 < t) for t in grid])
            fp = np.array([np.count_nonzero(p1 >= t) for t in grid])
            objective += (fp + 10 * fn) / len(y)
            missing += fn
        return grid[np.lexsort((grid, missing, objective))[0]]

    checked(independent_optimum() == t["min_cost"], "Independent threshold calculation")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "scores").mkdir()
        for name in TEST:
            with np.load(r / "scores" / f"{name}.npz", allow_pickle=False) as z:
                np.savez(path / "scores" / f"{name}.npz", **z)
        curve.to_csv(path / "validation_thresholds.csv", index=False)
        m = compare_scores(path, t)
        checked(len(m) == len(POOLS) * len(LABELS), "Missing metric rows")
        summarize(folds, path)
        for name in [
            "validation_thresholds",
            "metrics",
            "paired_errors",
            "review",
            "comparison",
            "lecture_settings",
            "grid",
            "paired",
        ]:
            same_csv(path / f"{name}.csv", r / f"{name}.csv")
    if (r / "xgboost_confirmation.csv").exists():
        q = pd.read_csv(r / "xgboost_confirmation.csv")
        checked(
            q.rows.sum() == 454468 and q.shared_groups.eq(0).all() and len(q) == 5,
            "Full fold check",
        )
    print(
        f"Verified the model, validation choice, fold summaries and all {len(m)} binary result rows."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Check all 45 pairs of partitions again"
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Recompute every validation and test prediction",
    )
    parser.add_argument(
        "--run", type=Path, default=ROOT, help="Separate complete run directory"
    )
    args = parser.parse_args()
    if args.audit:
        with tempfile.TemporaryDirectory() as temp:
            audit(Path(temp))
            for name in ("datasets", "overlap"):
                same_csv(
                    Path(temp) / f"{name}.csv", args.run / "results" / f"{name}.csv"
                )
            print("Recomputed 45 overlap checks from scratch.")
    verify(args.run, args.rescore)
