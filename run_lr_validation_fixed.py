"""Full-training validation and threshold sweep for PhishGuard Logistic Regression.

Run from the PhishGuard_Submission project root:
    python run_lr_validation.py

Uses training.parquet and the project's validation splits (iv, dev, validation).
It does NOT read or score external/test splits, modify the supplied model, or
modify existing results. Outputs are written to a new timestamped runs/ folder.
"""
import gc
import json
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import ROOT, VALID, checked, groups, identify, inputs, part, read, subset, tables
from src.predict import FEATURES

CANDIDATES = [
    ("LR_L2_balanced_C1", 1.0),
    ("LR_L2_balanced_C10", 10.0),
    ("LR_L2_balanced_C0.1", 0.1),
]
GRID = np.arange(1, 1000, dtype=np.float64) / 1000.0
COST_FN = 10.0
RECALL_TARGET = 0.95
MAX_FPR_TARGET = 0.05


def make_model(c):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            penalty="l2",
            C=c,
            solver="lbfgs",
            max_iter=3000,
            tol=1e-4,
            random_state=21,
            class_weight="balanced",
        ),
    )


def get_phishing_probability(model, x):
    clf = model.named_steps["logisticregression"]
    return model.predict_proba(x)[:, list(clf.classes_).index(0)]


def threshold_rows(name, y, p, config):
    phishing = y == 0  # PhishGuard encodes phishing as label 0.
    legitimate = ~phishing
    rows = []
    for t in GRID:
        alert = p >= t
        tp = int(np.sum(alert & phishing))
        fp = int(np.sum(alert & legitimate))
        fn = int(np.sum(~alert & phishing))
        tn = int(np.sum(~alert & legitimate))
        rows.append({
            "config": config,
            "split": name,
            "threshold": float(t),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "fpr": fp / max(1, fp + tn),
            "fnr": fn / max(1, fn + tp),
            "cost_fp_plus_10fn": fp + COST_FN * fn,
            "cost_per_row": (fp + COST_FN * fn) / len(y),
        })
    return rows


def pooled_threshold_table(frame):
    pooled = frame.groupby("threshold", as_index=False)[["TP", "FP", "FN", "TN"]].sum()
    pooled["precision"] = pooled.TP / (pooled.TP + pooled.FP).clip(lower=1)
    pooled["recall"] = pooled.TP / (pooled.TP + pooled.FN).clip(lower=1)
    pooled["f1"] = 2 * pooled.TP / (2 * pooled.TP + pooled.FP + pooled.FN).clip(lower=1)
    pooled["fpr"] = pooled.FP / (pooled.FP + pooled.TN).clip(lower=1)
    pooled["fnr"] = pooled.FN / (pooled.FN + pooled.TP).clip(lower=1)
    pooled["cost_fp_plus_10fn"] = pooled.FP + COST_FN * pooled.FN
    return pooled


def main():
    run_dir = ROOT / "runs" / ("lr-validation-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out = run_dir / "results"
    model_dir = run_dir / "models"
    out.mkdir(parents=True, exist_ok=False)
    model_dir.mkdir(parents=True, exist_ok=False)
    started = time.time()
    print(f"Output folder: {run_dir}", flush=True)
    print("Loading training data and rebuilding the original training-only reference...", flush=True)

    training = identify(read("training"))
    fit_rows, reference_rows = part(training, groups(training))
    reference = tables(reference_rows)
    checked(list(FEATURES) and len(FEATURES) == 148, f"Expected 148 project features, found {len(FEATURES)}")
    x_df = inputs(fit_rows, reference)
    checked(list(x_df.columns) == FEATURES, "Training feature order differs from app feature order")
    x = x_df.to_numpy(dtype=np.float64)
    y = fit_rows.label.to_numpy(dtype=int)
    checked(set(np.unique(y)) == {0, 1}, "Training labels must contain both classes")
    print(f"Training rows: {len(y):,}; training-only reference rows: {len(reference_rows):,}; features: {x.shape[1]}", flush=True)

    validation = {}
    for name in VALID:
        d = read(name)
        xx = inputs(d, reference)
        checked(list(xx.columns) == FEATURES, f"Feature order mismatch in {name}")
        validation[name] = (d.label.to_numpy(dtype=int), xx.to_numpy(dtype=np.float64))
        print(f"Loaded validation split {name}: {len(d):,} rows", flush=True)

    # Step 3: grouped learning curve for the leading candidate.
    print("\nRunning grouped learning-curve check for LR_L2_balanced_C1...", flush=True)
    learning_rows = []
    fit_group_ids = groups(fit_rows)
    for fraction in (0.25, 0.50, 1.00):
        if fraction == 1.00:
            sample_idx = np.arange(len(y))
        else:
            _, sample_idx = subset(fit_group_ids, fraction, 7140 + int(fraction * 100))
        curve_model = make_model(1.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with threadpool_limits(limits=1):
                curve_model.fit(x[sample_idx], y[sample_idx])
                train_probability = get_phishing_probability(curve_model, x[sample_idx])
        warning_messages = [str(w.message) for w in caught]
        train_f1 = f1_score(y[sample_idx] == 0, train_probability >= 0.5, zero_division=0)
        for name, (yv, xv) in validation.items():
            with threadpool_limits(limits=1):
                pv = get_phishing_probability(curve_model, xv)
            learning_rows.append({
                "config": "LR_L2_balanced_C1",
                "training_fraction": fraction,
                "training_rows": int(len(sample_idx)),
                "validation_split": name,
                "train_f1_at_0.5": float(train_f1),
                "validation_f1_at_0.5": float(f1_score(yv == 0, pv >= 0.5, zero_division=0)),
                "validation_precision_at_0.5": float(precision_score(yv == 0, pv >= 0.5, zero_division=0)),
                "validation_recall_at_0.5": float(recall_score(yv == 0, pv >= 0.5, zero_division=0)),
                "iterations": int(np.max(curve_model.named_steps["logisticregression"].n_iter_)),
                "converged": int(np.max(curve_model.named_steps["logisticregression"].n_iter_)) < curve_model.named_steps["logisticregression"].max_iter,
                "warning_count": len(warning_messages),
                "warnings": " | ".join(warning_messages[:2]),
            })
        print(f"  fraction={fraction:.0%}, rows={len(sample_idx):,}, train F1@0.5={train_f1:.5f}, warnings={len(warning_messages)}", flush=True)
        del curve_model, train_probability
        gc.collect()
    pd.DataFrame(learning_rows).to_csv(out / "lr_learning_curve.csv", index=False, float_format="%.12g")

    all_threshold_rows = []
    summaries = []
    selected_metric_rows = []
    for config, c in CANDIDATES:
        print(f"\nFitting {config} on the full prescribed training partition...", flush=True)
        model = make_model(c)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with threadpool_limits(limits=1):
                model.fit(x, y)
        warning_messages = [str(w.message) for w in caught]
        clf = model.named_steps["logisticregression"]
        converged = int(np.max(clf.n_iter_)) < clf.max_iter
        print(f"  iterations={int(np.max(clf.n_iter_))}; converged={converged}; warnings={len(warning_messages)}", flush=True)
        for message in warning_messages:
            print("  WARNING:", message, flush=True)

        per_split = {}
        config_rows = []
        for name, (yv, xv) in validation.items():
            with threadpool_limits(limits=1):
                p = get_phishing_probability(model, xv)
            checked(np.isfinite(p).all(), f"Non-finite validation scores for {config}/{name}")
            per_split[name] = (yv, p)
            rows = threshold_rows(name, yv, p, config)
            all_threshold_rows.extend(rows)
            config_rows.extend(rows)
            print(
                f"  {name}: ROC-AUC={roc_auc_score(yv == 0, p):.5f}; "
                f"PR-AUC={average_precision_score(yv == 0, p):.5f}; "
                f"F1@0.5={f1_score(yv == 0, p >= 0.5, zero_division=0):.5f}",
                flush=True,
            )

        frame = pd.DataFrame(config_rows)
        pooled = pooled_threshold_table(frame)
        best_f1 = pooled.sort_values(["f1", "threshold"], ascending=[False, False]).iloc[0]
        best_cost = pooled.sort_values(["cost_fp_plus_10fn", "threshold"], ascending=[True, False]).iloc[0]

        # Conservative threshold: highest threshold that keeps recall >= 95%
        # independently on EVERY validation split.
        eligible_recall = []
        for t in GRID:
            if all(np.sum((p >= t) & (yv == 0)) / max(1, np.sum(yv == 0)) >= RECALL_TARGET
                   for yv, p in per_split.values()):
                eligible_recall.append(float(t))
        recall_threshold = max(eligible_recall) if eligible_recall else None

        # Lowest threshold for which FPR is <=5% independently on every split.
        eligible_fpr = []
        for t in GRID:
            if all(np.sum((p >= t) & (yv == 1)) / max(1, np.sum(yv == 1)) <= MAX_FPR_TARGET
                   for yv, p in per_split.values()):
                eligible_fpr.append(float(t))
        low_fpr_threshold = min(eligible_fpr) if eligible_fpr else None

        settings = {
            "config": config,
            "C": c,
            "max_iterations": int(np.max(clf.n_iter_)),
            "converged": bool(converged),
            "warning_count": len(warning_messages),
            "roc_auc_mean": float(np.mean([roc_auc_score(v[0] == 0, v[1]) for v in per_split.values()])),
            "pr_auc_mean": float(np.mean([average_precision_score(v[0] == 0, v[1]) for v in per_split.values()])),
            "pooled_best_f1_threshold": float(best_f1.threshold),
            "pooled_best_f1": float(best_f1.f1),
            "pooled_best_f1_precision": float(best_f1.precision),
            "pooled_best_f1_recall": float(best_f1.recall),
            "minimum_cost_threshold_fp_plus_10fn": float(best_cost.threshold),
            "minimum_cost_value_fp_plus_10fn": float(best_cost.cost_fp_plus_10fn),
            "highest_threshold_with_recall_at_least_95pct_all_splits": recall_threshold,
            "lowest_threshold_with_fpr_at_most_5pct_all_splits": low_fpr_threshold,
            "threshold_cost_assumption": "1 false positive + 10 false negatives",
            "threshold_constraints": "95% minimum recall / 5% maximum FPR are reporting policies, not established project requirements",
        }
        summaries.append(settings)

        threshold_choices = [
            ("pooled_best_f1", settings["pooled_best_f1_threshold"]),
            ("minimum_cost_fp_plus_10fn", settings["minimum_cost_threshold_fp_plus_10fn"]),
            ("recall_at_least_95pct_all_splits", recall_threshold),
            ("fpr_at_most_5pct_all_splits", low_fpr_threshold),
        ]
        for mode, selected_t in threshold_choices:
            if selected_t is None:
                continue
            for split_name in VALID:
                selected_row = frame[(frame.split == split_name) & (np.isclose(frame.threshold, selected_t))]
                if len(selected_row) == 1:
                    record = selected_row.iloc[0].to_dict()
                    record["threshold_policy"] = mode
                    selected_metric_rows.append(record)

        joblib.dump({
            "model": model,
            "reference": reference,
            "features": FEATURES,
            "name": config,
            "phishing_label": 0,
            "validation_thresholds": {
                "pooled_best_f1": settings["pooled_best_f1_threshold"],
                "minimum_cost_fp_plus_10fn": settings["minimum_cost_threshold_fp_plus_10fn"],
                "recall_at_least_95pct_all_splits": recall_threshold,
                "fpr_at_most_5pct_all_splits": low_fpr_threshold,
            },
        }, model_dir / f"{config}.joblib", compress=3)
        print("  Threshold choices:", {k: settings[k] for k in [
            "pooled_best_f1_threshold",
            "minimum_cost_threshold_fp_plus_10fn",
            "highest_threshold_with_recall_at_least_95pct_all_splits",
            "lowest_threshold_with_fpr_at_most_5pct_all_splits",
        ]}, flush=True)
        del model
        gc.collect()

    pd.DataFrame(all_threshold_rows).to_csv(out / "lr_validation_thresholds.csv", index=False, float_format="%.12g")
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "lr_validation_summary.csv", index=False, float_format="%.12g")
    pd.DataFrame(selected_metric_rows).to_csv(out / "lr_validation_selected_metrics.csv", index=False, float_format="%.12g")
    metadata = {
        "purpose": "Full-training LR validation, grouped learning curve, and threshold sweep",
        "training_split": "training",
        "validation_splits": list(VALID),
        "external_test_splits_read": [],
        "threshold_grid": [float(GRID.min()), float(GRID.max()), 0.001],
        "false_negative_cost_multiplier": COST_FN,
        "recall_target": RECALL_TARGET,
        "max_fpr_target": MAX_FPR_TARGET,
        "features": len(FEATURES),
        "training_rows": len(y),
        "reference_rows": len(reference_rows),
        "note": "No external/test split or data/baselines files are read; original model and results remain unchanged.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n=== VALIDATION SUMMARY ===", flush=True)
    print(summary.to_string(index=False), flush=True)
    print(f"\nSaved learning curve: {out / 'lr_learning_curve.csv'}", flush=True)
    print(f"Saved threshold sweep: {out / 'lr_validation_thresholds.csv'}", flush=True)
    print(f"Saved selected-threshold metrics: {out / 'lr_validation_selected_metrics.csv'}", flush=True)
    print(f"Saved summary: {out / 'lr_validation_summary.csv'}", flush=True)
    print(f"Elapsed: {int(time.time() - started)} seconds", flush=True)
    print("External datasets were not accessed. Do not integrate a candidate yet.", flush=True)


if __name__ == "__main__":
    main()
