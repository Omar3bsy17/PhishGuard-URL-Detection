"""Stage 5: frozen external evaluation of Logistic Regression vs original Random Forest.

Run from the PhishGuard_Submission project root:
    python run_lr_external_evaluation.py

No external data is used for fitting, threshold selection, or calibration.
Outputs are written to a new runs/stage5-external-<timestamp>/results folder.
The supplied models, datasets, and existing results are never modified.
"""
import hashlib
import json
from datetime import datetime
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from src.data import DATA, TEST, checked, identify, inputs, read, sha, tables, checks
from src.predict import FEATURES, load_bundle

ROOT = Path(__file__).resolve().parent
LR_MODEL_PATH = (
    ROOT / "runs" / "lr-validation-20261221-154607" / "models"
    / "LR_L2_balanced_C10.joblib"
)
LR_THRESHOLD = 0.769
MAX_FPR = 0.05
# This RF threshold was selected on validation data to satisfy FPR <= 5%
# on each validation split. The shipped high-recall threshold is reported
# separately as a secondary reference, not used for the primary comparison.


def verify_data_checksums():
    expected = json.loads((DATA / "checksums.json").read_text(encoding="utf-8"))
    for rel, digest in expected.items():
        path = DATA / rel
        checked(path.is_file(), f"Missing dataset file: {rel}")
        checked(sha(path) == digest, f"Dataset checksum mismatch: {rel}")


def verify_boundaries(out):
    """Audit exact URLs, hosts, parent domains and 43-feature profiles."""
    names = ["training", "iv", "dev", "validation", *TEST]
    sets = {}
    count_rows = []
    for name in names:
        frame = identify(read(name))
        sets[name] = frame[["URL", "host", "domain", "vector"]]
        for source, part in frame.groupby("source", sort=False):
            count_rows.append({
                "split": name,
                "source": source,
                "rows": len(part),
                "phishing": int((part.label == 0).sum()),
                "legitimate": int((part.label == 1).sum()),
                "unique_domains": int(part.domain.nunique()),
            })
        print(f"Boundary audit loaded {name}: {len(frame):,} rows", flush=True)

    overlap_rows = []
    for left, right in combinations(names, 2):
        overlap_rows.append(checks(sets[left], sets[right], left, right))
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(out / "overlap_audit.csv", index=False)
    pd.DataFrame(count_rows).to_csv(out / "dataset_composition.csv", index=False)
    checked(
        not overlap[["URL", "host", "domain", "vector"]].to_numpy().any(),
        "Cross-split overlap detected. Stop and inspect overlap_audit.csv.",
    )
    print("Boundary audit passed: no shared URL/host/domain/43-feature profile.", flush=True)


def get_probability(model, x):
    classes = list(model.classes_) if hasattr(model, "classes_") else None
    if classes is None:
        clf = model.named_steps["logisticregression"]
        classes = list(clf.classes_)
    return model.predict_proba(x)[:, classes.index(0)]


def metric_row(split, model_name, threshold, y, probability, threshold_basis):
    phishing = y == 0
    legitimate = ~phishing
    flagged = probability >= threshold
    tp = int(np.sum(flagged & phishing))
    fp = int(np.sum(flagged & legitimate))
    fn = int(np.sum(~flagged & phishing))
    tn = int(np.sum(~flagged & legitimate))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    return {
        "split": split,
        "model": model_name,
        "threshold": float(threshold),
        "threshold_basis": threshold_basis,
        "rows": int(len(y)),
        "phishing_rows": int(phishing.sum()),
        "legitimate_rows": int(legitimate.sum()),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "roc_auc": float(roc_auc_score(phishing, probability)),
        "pr_auc": float(average_precision_score(phishing, probability)),
        "meets_fpr_5pct": bool(fpr <= MAX_FPR),
    }


def main():
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = ROOT / "runs" / f"stage5-external-{run_id}"
    out = run_dir / "results"
    out.mkdir(parents=True, exist_ok=False)
    print("Stage 5 output:", run_dir, flush=True)

    verify_data_checksums()
    verify_boundaries(out)

    checked(LR_MODEL_PATH.is_file(), f"Missing LR model: {LR_MODEL_PATH}")
    lr_bundle = joblib.load(LR_MODEL_PATH)
    checked(lr_bundle.get("name") == "LR_L2_balanced_C10",
            "Unexpected Logistic Regression model bundle.")
    checked(lr_bundle.get("features") == FEATURES,
            "LR feature order differs from the application.")
    lr_model = lr_bundle["model"]
    lr_reference = lr_bundle["reference"]

    rf_bundle = load_bundle()  # verifies the original RF SHA-256 and feature schema
    checked(rf_bundle["features"] == FEATURES,
            "RF feature order differs from the application.")
    checked(rf_bundle["reference"] == lr_reference,
            "LR and RF training-reference tables differ; comparison is not valid.")

    selection = json.loads((ROOT / "results" / "selection.json").read_text())
    rf_fpr5_threshold = float(selection["thresholds"]["low_false_alarms"])
    rf_shipped_high_recall = float(selection["thresholds"]["high_recall"])
    checked(0.0 < LR_THRESHOLD < 1.0 and 0.0 < rf_fpr5_threshold < 1.0,
            "Invalid frozen threshold.")
    print(
        f"Frozen LR: C=10, threshold={LR_THRESHOLD:.3f}; "
        f"RF FPR-constrained threshold={rf_fpr5_threshold:.3f}; "
        f"RF shipped high-recall threshold={rf_shipped_high_recall:.3f}",
        flush=True,
    )

    rows = []
    for split in TEST:
        frame = read(split)
        y = frame.label.to_numpy(dtype=np.int8)
        x_frame = inputs(frame, lr_reference)
        checked(list(x_frame.columns) == FEATURES,
                f"Feature order mismatch in external split {split}.")
        x = x_frame.to_numpy(dtype=np.float32, copy=False)
        checked(x.shape == (len(frame), len(FEATURES)),
                f"Unexpected feature matrix shape for {split}.")
        with threadpool_limits(limits=1):
            lr_p = get_probability(lr_model, x)
            rf_p = get_probability(rf_bundle["model"], x)
        checked(np.isfinite(lr_p).all() and np.isfinite(rf_p).all(),
                f"Non-finite predictions in {split}.")

        rows.append(metric_row(
            split, "Logistic Regression C=10", LR_THRESHOLD, y, lr_p,
            "Validation-selected threshold; max validation FPR <= 5%",
        ))
        rows.append(metric_row(
            split, "Original Random Forest (FPR<=5% policy)",
            rf_fpr5_threshold, y, rf_p,
            "Original validation-selected low_false_alarms threshold",
        ))
        # Secondary context: the RF's existing shipped high-recall mode.
        rows.append(metric_row(
            split, "Original Random Forest (shipped high-recall mode)",
            rf_shipped_high_recall, y, rf_p,
            "Existing shipped high_recall threshold; not the FPR<=5% policy",
        ))
        print(f"Evaluated {split}: {len(frame):,} rows", flush=True)
        del frame, x_frame, x, lr_p, rf_p

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "external_metrics_by_split.csv", index=False, float_format="%.12g")

    # Pooled confusion-count metrics across all six datasets; AUC is intentionally
    # not pooled because pooling unrelated dataset score distributions can mislead.
    pooled_rows = []
    for model_name, group in metrics.groupby("model", sort=False):
        tp, fp, fn, tn = (int(group[c].sum()) for c in ("TP", "FP", "FN", "TN"))
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        fpr = fp / max(1, fp + tn)
        fnr = fn / max(1, fn + tp)
        pooled_rows.append({
            "model": model_name,
            "datasets": len(group),
            "rows": int(group["rows"].sum()),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision, "recall": recall, "f1": f1,
            "fpr": fpr, "fnr": fnr,
            "worst_dataset_fpr": float(group.fpr.max()),
            "datasets_meeting_fpr_5pct": int(group.meets_fpr_5pct.sum()),
            "all_datasets_meet_fpr_5pct": bool(group.meets_fpr_5pct.all()),
            "note": "Pooled counts are descriptive; per-dataset results remain primary.",
        })
    pd.DataFrame(pooled_rows).to_csv(
        out / "external_metrics_pooled_counts.csv", index=False, float_format="%.12g"
    )

    metadata = {
        "purpose": "Frozen Stage 5 external evaluation: Logistic Regression vs original Random Forest",
        "external_splits": list(TEST),
        "external_data_used_for_training": False,
        "external_data_used_for_threshold_selection": False,
        "logistic_regression": {
            "model": "LR_L2_balanced_C10",
            "C": 10.0,
            "threshold": LR_THRESHOLD,
            "threshold_selected_on": ["iv", "dev", "validation"],
        },
        "random_forest": {
            "model": rf_bundle["name"],
            "fpr_constrained_threshold": rf_fpr5_threshold,
            "fpr_constrained_threshold_selected_on": ["iv", "dev", "validation"],
            "existing_shipped_high_recall_threshold": rf_shipped_high_recall,
        },
        "max_fpr_requirement": MAX_FPR,
        "feature_count": len(FEATURES),
        "training_reference_tables_match": True,
        "original_random_forest_artifact_modified": False,
        "existing_application_model_modified": False,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\n=== EXTERNAL RESULTS BY DATASET ===", flush=True)
    print(metrics[[
        "split", "model", "threshold", "precision", "recall", "f1",
        "fpr", "roc_auc", "pr_auc", "meets_fpr_5pct"
    ]].to_string(index=False), flush=True)
    print("\nSaved results to:", out, flush=True)


if __name__ == "__main__":
    main()
