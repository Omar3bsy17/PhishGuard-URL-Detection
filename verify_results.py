"""Offline audit of reported counts using the saved unrounded test scores."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.compare import summarize
from src.data import ROOT, TEST, audit, checked, read, sha
from src.evaluate import compare_scores
from src.selection import shortlist
from src.train import validate_files


def verify():
    validate_files()
    r = ROOT / "results"
    cfg = json.loads((r / "selection.json").read_text())
    checked(
        sha(ROOT / "models/forest.joblib")
        == (ROOT / "models/forest.sha256").read_text().strip(),
        "Model checksum",
    )
    checked(
        sha(r / "selection.json") == (r / "selection.sha256").read_text().strip(),
        "Selection checksum",
    )
    for name in ["overlap", "fold_overlap", "ref_overlap"]:
        d = pd.read_csv(r / f"{name}.csv")
        checked(
            (d[["URL", "host", "domain", "vector"]] == 0).all().all(),
            "A split has shared data",
        )
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)
        (path / "scores").mkdir()
        for name in TEST:
            y = read(name).label.to_numpy()
            with (
                np.load(r / "scores" / f"{name}.npz", allow_pickle=False) as data,
                np.load(
                    ROOT / "data" / "baselines" / f"{name}.npz", allow_pickle=False
                ) as past,
            ):
                checked(np.array_equal(y, data["label"]), "Test labels")
                checked(
                    all(
                        np.array_equal(data[k], past[k])
                        for k in ["label", "experimental", "original"]
                    ),
                    "Baseline records",
                )
                checked(
                    all(
                        np.isfinite(data[k]).all()
                        and data[k].min() >= 0
                        and data[k].max() <= 1
                        for k in data.files
                    ),
                    "Score range",
                )
                np.savez(path / "scores" / f"{name}.npz", **data)
        compare_scores(path, cfg["thresholds"])
        scores = pd.read_csv(r / "fold_scores.csv", float_precision="round_trip")
        checked(scores.groupby("key").fold.nunique().eq(5).all(), "CV coverage")
        summarize(scores, path)
        for name in [
            "metrics",
            "paired_errors",
            "review",
            "comparison",
            "lecture_settings",
            "grid",
            "paired",
        ]:
            pd.testing.assert_frame_equal(
                pd.read_csv(path / f"{name}.csv"),
                pd.read_csv(r / f"{name}.csv"),
                atol=1e-10,
                rtol=1e-9,
            )
    curve = pd.read_csv(r / "validation_thresholds.csv")
    checked(len(curve) == 3 * 3 * 1001, "Threshold sweep size")
    checked((curve.cost == curve.fp + 10 * curve.fn).all(), "Validation costs")
    checked(
        (
            curve.eligible == (curve.fn <= curve.split.map(cfg["validation_fn_limits"]))
        ).all(),
        "Recall constraints",
    )
    best = {}
    for k in shortlist(r):
        q = (
            curve[curve.key == k]
            .groupby("cutoff")
            .agg(
                cost=("cost_per_row", "mean"),
                eligible=("eligible", "all"),
                fn=("fn", "sum"),
            )
        )
        best[k] = q[q.eligible].sort_values(["cost", "fn"]).iloc[0]
    selected = min(best, key=lambda k: best[k].cost)
    checked(
        selected == cfg["selected"]
        and best[selected].name == cfg["thresholds"]["high_recall"],
        "Threshold selection",
    )
    checked(len(pd.read_csv(r / "folds.csv")) == 62696, "Development sample size")
    checked(
        pd.read_csv(r / "forest_confirmation.csv").rows.sum() == 454468,
        "Confirmation coverage",
    )
    print(
        "Checks passed for data hashes, model, five-fold scores, choice of cutoff and all 28 binary result rows."
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Recompute every held-out boundary from the URL strings",
    )
    if parser.parse_args().audit:
        with tempfile.TemporaryDirectory() as temp:
            audit(Path(temp))
            pd.testing.assert_frame_equal(
                pd.read_csv(Path(temp) / "overlap.csv"),
                pd.read_csv(ROOT / "results/overlap.csv"),
            )
            print("Recomputed 45 overlap checks from scratch.")
    verify()
