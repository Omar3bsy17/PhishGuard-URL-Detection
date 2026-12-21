"""Group-aware Logistic Regression learning curve for PhishGuard.

Run from the project root:
    python -m src.lr_learning_curve

Uses only the training partition. It reproduces compare.py's 10% grouped
development sample, five StratifiedGroupKFold folds (seed 21), and per-fold
29% training-only reference split (seed 202). The 25/50/75% subsets are
nested whole-group samples; the reference table is held fixed within each fold.
"""

import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import (
    ROOT,
    checked,
    checks,
    groups,
    identify,
    inputs,
    part,
    read,
    subset,
    tables,
)


FRACTIONS = (0.25, 0.50, 0.75, 1.00)
LR_CONFIG = {
    "model": "LogisticRegression",
    "penalty": "l2",
    "C": 1.0,
    "class_weight": "balanced",
    "solver": "lbfgs",
    "max_iter": 5000,
    "threshold": 0.5,
    "phishing_label": 0,
}


def make_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=5000,
            random_state=0,
        ),
    )


def metrics_for(y_true, y_pred):
    # Label 0 is phishing, so it is the positive class for all reported metrics.
    tp, fn, fp, tn = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    fpr = fp / (fp + tn) if fp + tn else 0.0
    fnr = fn / (fn + tp) if fn + tp else 0.0
    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
    }


def main():
    work = ROOT / "runs" / ("lr-learning-curve-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out = work / "results"
    out.mkdir(parents=True, exist_ok=False)
    print("Output:", work, flush=True)

    # Exactly the same whole-group 10% development sample used by compare.py.
    training = identify(read("training"))
    _, sample_idx = subset(groups(training), 0.10, 714)
    development = training.iloc[sample_idx].copy()
    development_groups = groups(development)
    labels = development.label.to_numpy(dtype=int)

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=21)
    fold_rows = []
    fold_sizes = []
    overlap_rows = []
    fold_assignment = np.zeros(len(development), dtype=np.int8)

    print(
        "Training rows:", len(training),
        "| grouped development rows:", len(development),
        "| features expected: 148",
        flush=True,
    )

    for fold, (train_idx, held_idx) in enumerate(
        cv.split(development, labels, development_groups), start=1
    ):
        fold_assignment[held_idx] = fold
        fold_train = development.iloc[train_idx]
        held = development.iloc[held_idx]
        fold_train_groups = development_groups[train_idx]

        # Preserve the project's training-only reference construction.
        fit, reference = part(fold_train, fold_train_groups)
        overlap_rows.append(
            {"fold": fold, **checks(fold_train, held, "fold_train", "held")}
        )
        overlap_rows.append(
            {"fold": fold, **checks(fit, reference, "classifier_fit", "reference")}
        )

        reference_tables = tables(reference)
        x = inputs(fit, reference_tables).to_numpy(dtype=float)
        z = inputs(held, reference_tables).to_numpy(dtype=float)
        y = fit.label.to_numpy(dtype=int)
        y_held = held.label.to_numpy(dtype=int)
        checked(x.shape[1] == 148 and z.shape[1] == 148, "Expected 148 features")

        fit_groups = groups(fit)
        fold_sizes.append(
            {
                "fold": fold,
                "fold_train_rows": len(fold_train),
                "held_rows": len(held),
                "classifier_fit_rows": len(fit),
                "reference_rows": len(reference),
                "fit_phishing": int((y == 0).sum()),
                "fit_legitimate": int((y == 1).sum()),
                "held_phishing": int((y_held == 0).sum()),
                "held_legitimate": int((y_held == 1).sum()),
                "fit_groups": int(np.unique(fit_groups).size),
            }
        )

        # Same GroupShuffleSplit seed across fractions makes the smaller
        # whole-group samples nested within the larger samples.
        previous_group_set = set()
        for fraction in FRACTIONS:
            if fraction == 1.0:
                chosen = np.arange(len(y), dtype=int)
            else:
                _, chosen = subset(fit_groups, fraction, 4100 + fold)

            chosen_groups = set(fit_groups[chosen].tolist())
            checked(
                previous_group_set.issubset(chosen_groups),
                f"Non-nested group sample in fold {fold} at {fraction}",
            )
            previous_group_set = chosen_groups

            x_sample = x[chosen]
            y_sample = y[chosen]
            model = make_model()

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with (
                    threadpool_limits(limits=1, user_api="blas"),
                    threadpool_limits(limits=1, user_api="openmp"),
                ):
                    model.fit(x_sample, y_sample)
                    train_pred = model.predict(x_sample)
                    held_pred = model.predict(z)

            train_metrics = metrics_for(y_sample, train_pred)
            held_metrics = metrics_for(y_held, held_pred)
            lr = model.named_steps["logisticregression"]
            warning_text = " | ".join(str(w.message) for w in caught)
            convergence_warning = any(
                issubclass(w.category, ConvergenceWarning) for w in caught
            )

            fold_rows.append(
                {
                    "fold": fold,
                    "fraction_requested": fraction,
                    "fraction_of_fit_rows": len(chosen) / len(y),
                    "train_rows": len(chosen),
                    "train_phishing": int((y_sample == 0).sum()),
                    "train_legitimate": int((y_sample == 1).sum()),
                    "train_groups": int(np.unique(fit_groups[chosen]).size),
                    "held_rows": len(y_held),
                    "train_f1": train_metrics["f1"],
                    "held_f1": held_metrics["f1"],
                    "generalization_gap": train_metrics["f1"] - held_metrics["f1"],
                    "train_precision": train_metrics["precision"],
                    "held_precision": held_metrics["precision"],
                    "train_recall": train_metrics["recall"],
                    "held_recall": held_metrics["recall"],
                    "held_fpr": held_metrics["fpr"],
                    "held_fnr": held_metrics["fnr"],
                    "held_tp": held_metrics["tp"],
                    "held_fn": held_metrics["fn"],
                    "held_fp": held_metrics["fp"],
                    "held_tn": held_metrics["tn"],
                    "n_iter": int(np.max(lr.n_iter_)),
                    "convergence_warning": bool(convergence_warning),
                    "warnings": warning_text,
                }
            )
            print(
                f"fold={fold} fraction={fraction:.0%} rows={len(chosen)} "
                f"train_F1={train_metrics['f1']:.4f} "
                f"held_F1={held_metrics['f1']:.4f} "
                f"gap={train_metrics['f1'] - held_metrics['f1']:.4f} "
                f"iterations={int(np.max(lr.n_iter_))} "
                f"convergence_warning={convergence_warning}",
                flush=True,
            )

        pd.DataFrame(fold_rows).to_csv(out / "lr_learning_curve_folds.csv", index=False)
        pd.DataFrame(fold_sizes).to_csv(out / "fold_sizes.csv", index=False)
        pd.DataFrame(overlap_rows).to_csv(out / "overlap_audit.csv", index=False)

    checked((fold_assignment > 0).all(), "At least one development row was not held out")
    pd.DataFrame(
        {"development_row_index": sample_idx, "fold": fold_assignment}
    ).to_csv(out / "fold_assignments.csv", index=False)

    raw = pd.DataFrame(fold_rows)
    summary = (
        raw.groupby("fraction_requested", sort=True)
        .agg(
            rows_mean=("train_rows", "mean"),
            rows_min=("train_rows", "min"),
            rows_max=("train_rows", "max"),
            train_f1_mean=("train_f1", "mean"),
            train_f1_sd=("train_f1", "std"),
            held_f1_mean=("held_f1", "mean"),
            held_f1_sd=("held_f1", "std"),
            gap_mean=("generalization_gap", "mean"),
            gap_sd=("generalization_gap", "std"),
            held_precision_mean=("held_precision", "mean"),
            held_recall_mean=("held_recall", "mean"),
            held_fpr_mean=("held_fpr", "mean"),
            held_fnr_mean=("held_fnr", "mean"),
            max_iterations=("n_iter", "max"),
            convergence_warnings=("convergence_warning", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(out / "lr_learning_curve_summary.csv", index=False)

    metadata = {
        "config": LR_CONFIG,
        "training_partition_only": True,
        "external_partitions_read": [],
        "development_sample": "GroupShuffleSplit test_size=0.10, random_state=714",
        "cv": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=21)",
        "per_fold_reference_split": "GroupShuffleSplit test_size=0.29, random_state=202",
        "learning_curve_sampling": (
            "Nested whole-group GroupShuffleSplit subsets at 25/50/75%; "
            "100% uses all classifier-fit rows; seed=4100+fold"
        ),
        "threshold_note": "0.5 is diagnostic only; no operating threshold selected",
        "feature_count": 148,
        "fractions": list(FRACTIONS),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nSUMMARY", flush=True)
    print(summary.to_string(index=False), flush=True)
    print("\nCompleted. No source datasets or shipped model were modified.", flush=True)
    print("Results:", out, flush=True)


if __name__ == "__main__":
    main()
