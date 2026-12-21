"""Controlled Logistic Regression feature-group ablation for PhishGuard.

Run from the PhishGuard_Submission project root:
    python run_lr_context_subgroup_ablation.py

Uses only training data for grouped CV and the prescribed validation splits
(iv, dev, validation) for independent validation reporting. It does not read
any external test split, modify the shipped RF/LR models, change datasets, or
select a threshold. All candidates use LR L2, C=10, class_weight='balanced',
StandardScaler, the same deterministic grouped folds, and threshold 0.5.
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
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             confusion_matrix)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data import ROOT, VALID, checked, groups, identify, inputs, part, read, subset
from src.predict import FEATURES
from src.feature_extraction import FEATURE_ORDER
from src.url_signals import columns as URL_STAT_COLUMNS
from src.context_signals import context_cols

SEED_SAMPLE = 714
SEED_FOLDS = 21
THRESHOLD = 0.5
C = 10.0


def feature_groups():
    structural = list(FEATURE_ORDER)
    url_stats = list(URL_STAT_COLUMNS)
    context = list(context_cols)
    checked(len(structural) == 43, f"Expected 43 structural features, got {len(structural)}")
    checked(len(url_stats) == 60, f"Expected 60 URL-statistics features, got {len(url_stats)}")
    checked(len(context) == 45, f"Expected 45 context features, got {len(context)}")
    checked(structural + url_stats + context == list(FEATURES),
            "Feature groups/order do not exactly match the shipped 148-feature schema")

    # The 45 context features are five consecutive, named groups of nine.
    context_groups = [
        "domain_triples", "host_fives", "path_fives", "host_terms", "initial_folder"
    ]
    result = {
        "A_all_148": list(FEATURES),
        "B_no_context_103": structural + url_stats,
    }
    for i, group_name in enumerate(context_groups):
        removed = set(context[i * 9:(i + 1) * 9])
        kept = [name for name in FEATURES if name not in removed]
        checked(len(removed) == 9 and len(kept) == 139,
                f"Unexpected feature count while removing {group_name}")
        result[f"drop_{group_name}_139"] = kept
    return result


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, solver="lbfgs", max_iter=5000,
                           tol=1e-4, random_state=21, class_weight="balanced"),
    )


def metrics(y, score, threshold=THRESHOLD):
    # Class 0 is phishing. Convert to binary truth/prediction for explicit counts.
    truth = (np.asarray(y) == 0).astype(int)
    pred = (np.asarray(score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    return {
        "rows": int(len(truth)), "threshold": float(threshold),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        "precision": float(precision_score(truth, pred, zero_division=0)),
        "recall": float(recall_score(truth, pred, zero_division=0)),
        "f1": float(f1_score(truth, pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if fp + tn else 0.0,
        "fnr": float(fn / (fn + tp)) if fn + tp else 0.0,
        "roc_auc": float(roc_auc_score(truth, score)) if len(np.unique(truth)) == 2 else None,
        "pr_auc": float(average_precision_score(truth, score)) if len(np.unique(truth)) == 2 else None,
    }


def main():
    run_dir = ROOT / "runs" / ("lr-feature-ablation-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out = run_dir / "results"
    out.mkdir(parents=True, exist_ok=False)
    groups_by_candidate = feature_groups()
    print(f"Output folder: {run_dir}", flush=True)
    print("Loading training data for matched grouped CV...", flush=True)
    training = identify(read("training"))
    _, sample_idx = subset(groups(training), 0.10, SEED_SAMPLE)
    dev = training.iloc[sample_idx].copy()
    dev_groups = groups(dev)
    labels = dev.label.to_numpy(dtype=int)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED_FOLDS)

    fold_rows = []
    started = time.time()
    for fold, (train_idx, held_idx) in enumerate(cv.split(dev, labels, dev_groups), 1):
        fold_train = dev.iloc[train_idx]
        fold_held = dev.iloc[held_idx]
        fit_rows, reference_rows = part(fold_train, dev_groups[train_idx])
        ref_tables = __import__("src.data", fromlist=["tables"]).tables(reference_rows)
        x_df = inputs(fit_rows, ref_tables)
        z_df = inputs(fold_held, ref_tables)
        checked(list(x_df.columns) == list(FEATURES) == list(z_df.columns), "CV feature schema mismatch")
        y_fit = fit_rows.label.to_numpy(dtype=int)
        y_held = fold_held.label.to_numpy(dtype=int)
        print(f"Fold {fold}/5: fit={len(y_fit):,}, reference={len(reference_rows):,}, held={len(y_held):,}", flush=True)
        for name, cols in groups_by_candidate.items():
            model = make_model()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with threadpool_limits(limits=1):
                    model.fit(x_df[cols].to_numpy(dtype=np.float64), y_fit)
                    score = model.predict_proba(z_df[cols].to_numpy(dtype=np.float64))[:, list(model.classes_).index(0)]
            row = {"fold": fold, "candidate": name, "feature_count": len(cols), **metrics(y_held, score)}
            row["warning_count"] = len(caught)
            row["warnings"] = " | ".join(str(w.message) for w in caught[:2])
            fold_rows.append(row)
            print(f"  {name}: F1={row['f1']:.4f}, recall={row['recall']:.4f}, FPR={row['fpr']:.4f}", flush=True)
            del model, score
            gc.collect()
        pd.DataFrame(fold_rows).to_csv(out / "cv_fold_metrics.csv", index=False)

    cv_frame = pd.DataFrame(fold_rows)
    summary = cv_frame.groupby(["candidate", "feature_count"], as_index=False).agg(
        cv_f1_mean=("f1", "mean"), cv_f1_sd=("f1", "std"),
        cv_precision_mean=("precision", "mean"), cv_recall_mean=("recall", "mean"),
        cv_fpr_mean=("fpr", "mean"), cv_roc_auc_mean=("roc_auc", "mean"),
        cv_pr_auc_mean=("pr_auc", "mean"), warning_folds=("warning_count", lambda s: int((s > 0).sum())),
    )
    summary.to_csv(out / "cv_summary.csv", index=False)

    # Prescribed validation only: train each candidate on the same full-training
    # fit/reference partition; report at the fixed diagnostic threshold 0.5.
    print("\nFitting candidates on the prescribed training fit/reference partition...", flush=True)
    fit_rows, reference_rows = part(training, groups(training))
    ref_tables = __import__("src.data", fromlist=["tables"]).tables(reference_rows)
    x_df = inputs(fit_rows, ref_tables)
    checked(list(x_df.columns) == list(FEATURES), "Full-training feature schema mismatch")
    validation_data = {}
    for split in VALID:
        d = identify(read(split))
        xx = inputs(d, ref_tables)
        checked(list(xx.columns) == list(FEATURES), f"Validation schema mismatch: {split}")
        validation_data[split] = (d.label.to_numpy(dtype=int), xx)
        print(f"Loaded validation {split}: {len(d):,} rows", flush=True)

    validation_rows = []
    for name, cols in groups_by_candidate.items():
        model = make_model()
        with threadpool_limits(limits=1):
            model.fit(x_df[cols].to_numpy(dtype=np.float64), fit_rows.label.to_numpy(dtype=int))
        for split, (y, xx) in validation_data.items():
            score = model.predict_proba(xx[cols].to_numpy(dtype=np.float64))[:, list(model.classes_).index(0)]
            validation_rows.append({"candidate": name, "feature_count": len(cols), "split": split, **metrics(y, score)})
        del model
        gc.collect()
    pd.DataFrame(validation_rows).to_csv(out / "validation_metrics_threshold_0_5.csv", index=False)

    metadata = {
        "purpose": "Controlled one-context-subgroup-at-a-time ablation; no external test data read",
        "feature_groups": {k: len(v) for k, v in groups_by_candidate.items()},
        "feature_group_order_verified_against_project_schema": True,
        "model": "StandardScaler + LogisticRegression(L2, C=10, class_weight=balanced, lbfgs, max_iter=5000)",
        "cv": "5-fold StratifiedGroupKFold on deterministic 10% grouped training sample",
        "sample_seed": SEED_SAMPLE, "fold_seed": SEED_FOLDS,
        "threshold": THRESHOLD,
        "validation_splits": list(VALID),
        "external_splits_read": [],
        "models_modified": False, "datasets_modified": False,
        "threshold_selection_performed": False,
        "context_groups": ["domain_triples", "host_fives", "path_fives", "host_terms", "initial_folder"],
        "note": "Each candidate removes exactly one nine-feature context subgroup from the full 148-feature model. Ablation associations are not causal proof. No external data is read; validation metrics are at fixed 0.5.",
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n=== CV SUMMARY ===")
    print(summary.sort_values("cv_f1_mean", ascending=False).to_string(index=False))
    print(f"\nResults saved to: {out}", flush=True)


if __name__ == "__main__":
    main()
