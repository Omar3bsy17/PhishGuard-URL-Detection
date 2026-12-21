"""Grouped-CV Logistic Regression experiments for PhishGuard.

Run from the PhishGuard_Submission project root:
    python run_lr_experiments.py

This script reads the original Parquet files and writes a separate timestamped
run under runs/. It does not modify the supplied model or existing results.
"""
import gc
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import (
    ROOT, read, identify, groups, subset, part, tables, inputs, checked
)


def candidates():
    # Baseline reproduces the project's original LogisticRegression settings.
    configs = [
        ("LR_baseline_L2_C1", "l2", 1.0, None, None),
    ]
    for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
        configs.append((f"LR_L2_C{c:g}", "l2", c, None, None))
    for c in [0.01, 0.1, 1.0, 10.0]:
        configs.append((f"LR_L1_C{c:g}", "l1", c, None, None))
    for c in [0.1, 1.0, 10.0]:
        configs.append((f"LR_ENet_C{c:g}_r0.5", "elasticnet", c, 0.5, None))
    for c in [0.1, 1.0, 10.0]:
        configs.append((f"LR_L2_balanced_C{c:g}", "l2", c, None, "balanced"))
    return configs


def make_model(penalty, c, l1_ratio, class_weight):
    kwargs = dict(
        C=c,
        penalty=penalty,
        max_iter=3000,
        tol=1e-4,
        random_state=21,
        class_weight=class_weight,
    )
    if penalty == "elasticnet":
        kwargs["solver"] = "saga"
        kwargs["l1_ratio"] = l1_ratio
    elif penalty == "l1":
        kwargs["solver"] = "saga"
    else:
        kwargs["solver"] = "lbfgs"
    return make_pipeline(StandardScaler(), LogisticRegression(**kwargs))


def main():
    run_dir = ROOT / "runs" / ("lr-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out = run_dir / "results"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output folder: {run_dir}", flush=True)

    print("Loading and identifying training rows...", flush=True)
    data = identify(read("training"))
    # Match the project's established, deterministic 10% grouped-CV development sample.
    _, sample_idx = subset(groups(data), 0.10, 714)
    dev = data.iloc[sample_idx].copy()
    group_ids = groups(dev)
    labels = dev.label.to_numpy(dtype=int)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=21)

    configs = candidates()
    records = []
    start = time.time()

    for fold, (train_idx, held_idx) in enumerate(cv.split(dev, labels, group_ids), 1):
        fold_train = dev.iloc[train_idx]
        fold_held = dev.iloc[held_idx]
        train_groups = group_ids[train_idx]

        fit_rows, reference_rows = part(fold_train, train_groups)
        reference_tables = tables(reference_rows)
        x_df = inputs(fit_rows, reference_tables)
        z_df = inputs(fold_held, reference_tables)
        x = x_df.to_numpy(dtype=np.float64)
        z = z_df.to_numpy(dtype=np.float64)
        y = fit_rows.label.to_numpy(dtype=int)
        y_held = fold_held.label.to_numpy(dtype=int)

        print(
            f"\nFold {fold}/5: fit={len(y):,}, reference={len(reference_rows):,}, "
            f"held={len(y_held):,}, features={x.shape[1]}",
            flush=True,
        )

        for name, penalty, c, l1_ratio, class_weight in configs:
            model = make_model(penalty, c, l1_ratio, class_weight)
            warning_messages = []
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with threadpool_limits(limits=1):
                    model.fit(x, y)
                    pred_train = model.predict(x)
                    pred_held = model.predict(z)
                warning_messages = [str(w.message) for w in caught]

            clf = model.named_steps["logisticregression"]
            rec = {
                "fold": fold,
                "config": name,
                "penalty": penalty,
                "C": c,
                "l1_ratio": l1_ratio,
                "class_weight": class_weight or "none",
                "train_f1": f1_score(y, pred_train, pos_label=0, zero_division=0),
                "held_f1": f1_score(y_held, pred_held, pos_label=0, zero_division=0),
                "held_precision": precision_score(y_held, pred_held, pos_label=0, zero_division=0),
                "held_recall": recall_score(y_held, pred_held, pos_label=0, zero_division=0),
                "iterations": int(np.max(clf.n_iter_)),
                "converged": int(np.max(clf.n_iter_)) < clf.max_iter,
                "warning_count": len(warning_messages),
                "warnings": " | ".join(warning_messages[:2]),
            }
            records.append(rec)
            print(
                f"  {name}: held F1={rec['held_f1']:.4f}, "
                f"train F1={rec['train_f1']:.4f}, "
                f"iterations={rec['iterations']}, "
                f"warnings={rec['warning_count']}, "
                f"elapsed={int(time.time()-start)}s",
                flush=True,
            )
            del model, pred_train, pred_held
            gc.collect()

        pd.DataFrame(records).to_csv(out / "lr_fold_scores.csv", index=False)

    frame = pd.DataFrame(records)
    summary = (
        frame.groupby(["config", "penalty", "C", "l1_ratio", "class_weight"], dropna=False)
        .agg(
            cv_f1_mean=("held_f1", "mean"),
            cv_f1_sd=("held_f1", "std"),
            train_f1_mean=("train_f1", "mean"),
            precision_mean=("held_precision", "mean"),
            recall_mean=("held_recall", "mean"),
            max_iterations=("iterations", "max"),
            converged_folds=("converged", "sum"),
            warning_folds=("warning_count", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )
    summary["generalization_gap"] = summary["train_f1_mean"] - summary["cv_f1_mean"]
    summary = summary.sort_values(
        ["cv_f1_mean", "generalization_gap"], ascending=[False, True]
    )
    summary.to_csv(out / "lr_summary.csv", index=False)

    metadata = {
        "method": "5-fold StratifiedGroupKFold on deterministic 10% grouped training sample",
        "fold_seed": 21,
        "sample_seed": 714,
        "positive_class_for_metrics": 0,
        "feature_count": int(x.shape[1]),
        "rows_in_development_sample": int(len(dev)),
        "candidate_count": len(configs),
        "note": "No external test sets used; supplied model and existing results were not modified.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n=== LOGISTIC REGRESSION RESULTS (ranked by grouped CV F1) ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nSaved detailed fold results to: {out / 'lr_fold_scores.csv'}")
    print(f"Saved summary to: {out / 'lr_summary.csv'}")
    print("\nNext: inspect top candidates, then evaluate the selected candidate on validation/external sets.")
    print("Do not choose a model based on external test results.")


if __name__ == "__main__":
    main()
