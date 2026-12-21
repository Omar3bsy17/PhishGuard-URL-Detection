"""Compare validation feature distributions against matching training sources.

This is a diagnostic-only experiment:
- Uses training, IV, DEV and validation only.
- Compares each validation split with its matching source inside training:
    IV         -> PhiUSIIL
    DEV        -> DeepURLBench
    validation -> DeepURLBench
- Also compares each validation split with the complete training-fit partition.
- Does not fit a classifier, select a threshold, read external splits, or alter data/models.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ROOT, VALID, identify, inputs, groups, part, read, tables

EXPECTED_VALID = ("iv", "dev", "validation")
MATCHING_SOURCE = {
    "iv": "PhiUSIIL",
    "dev": "DeepURLBench",
    "validation": "DeepURLBench",
}
BATCH_SIZE = 5000


def summarize_features(frame, reference):
    count = 0
    sums = sums_sq = zero_counts = None
    feature_names = None

    for start in range(0, len(frame), BATCH_SIZE):
        batch = inputs(frame.iloc[start:start + BATCH_SIZE], reference)
        values = batch.to_numpy(dtype=np.float64, copy=False)

        if feature_names is None:
            feature_names = list(batch.columns)
            sums = np.zeros(values.shape[1], dtype=np.float64)
            sums_sq = np.zeros(values.shape[1], dtype=np.float64)
            zero_counts = np.zeros(values.shape[1], dtype=np.int64)

        sums += values.sum(axis=0)
        sums_sq += np.square(values).sum(axis=0)
        zero_counts += np.count_nonzero(values == 0, axis=0)
        count += len(values)

    if count == 0:
        raise ValueError("Empty source/class subset encountered.")

    mean = sums / count
    variance = np.maximum(sums_sq / count - mean**2, 0.0)
    return {
        "n": count,
        "features": feature_names,
        "mean": mean,
        "variance": variance,
        "zero_rate": zero_counts / count,
    }


def main():
    if tuple(VALID) != EXPECTED_VALID:
        raise RuntimeError(
            f"Expected VALID={EXPECTED_VALID}, received {tuple(VALID)}. "
            "Stopping to preserve the established split definitions."
        )

    run_dir = ROOT / "runs" / (
        "lr-source-matched-diagnostics-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    out = run_dir / "results"
    out.mkdir(parents=True, exist_ok=False)

    print("Output folder:", run_dir, flush=True)
    print("Reading training and prescribed validation splits only.", flush=True)

    training = identify(read("training"))
    valid_frames = {name: identify(read(name)) for name in VALID}

    fit_rows, reference_rows = part(training, groups(training))
    reference = tables(reference_rows)
    print(
        f"Training total={len(training):,}; fit={len(fit_rows):,}; "
        f"reference={len(reference_rows):,}",
        flush=True,
    )

    count_rows = []
    result_rows = []

    # Cache statistics by source/class in training and by split/class in validation.
    training_stats = {}
    validation_stats = {}

    for source in sorted(fit_rows.source.dropna().unique()):
        for label, class_name in [(0, "phishing"), (1, "legitimate")]:
            subset = fit_rows.loc[
                (fit_rows.source == source) & (fit_rows.label == label)
            ].reset_index(drop=True)
            if len(subset) == 0:
                continue
            print(
                f"Training stats: {source} / {class_name}: {len(subset):,} rows",
                flush=True,
            )
            training_stats[(source, label)] = summarize_features(subset, reference)
            count_rows.append({
                "dataset": "training_fit",
                "source": source,
                "class": class_name,
                "rows": len(subset),
            })

    for split, frame in valid_frames.items():
        source = MATCHING_SOURCE[split]
        for label, class_name in [(0, "phishing"), (1, "legitimate")]:
            subset = frame.loc[frame.label == label].reset_index(drop=True)
            if len(subset) == 0:
                raise ValueError(f"{split}/{class_name} has no rows.")
            print(
                f"Validation stats: {split} / {class_name}: {len(subset):,} rows",
                flush=True,
            )
            validation_stats[(split, label)] = summarize_features(subset, reference)
            count_rows.append({
                "dataset": split,
                "source": source,
                "class": class_name,
                "rows": len(subset),
            })

            candidates = [
                ("all_training_sources", None),
                (f"matching_training_source:{source}", source),
            ]

            for comparison_name, selected_source in candidates:
                if selected_source is None:
                    train_subset = fit_rows.loc[fit_rows.label == label].reset_index(drop=True)
                    train_stats = summarize_features(train_subset, reference)
                    train_n = len(train_subset)
                else:
                    train_stats = training_stats.get((selected_source, label))
                    train_subset = fit_rows.loc[
                        (fit_rows.source == selected_source) & (fit_rows.label == label)
                    ]
                    train_n = len(train_subset)
                    if train_stats is None:
                        raise ValueError(
                            f"No training-fit rows for {selected_source}/{class_name}"
                        )

                val_stats = validation_stats[(split, label)]
                if train_stats["features"] != val_stats["features"]:
                    raise RuntimeError("Feature columns differ.")

                pooled_sd = np.sqrt(
                    (train_stats["variance"] + val_stats["variance"]) / 2.0
                )
                denominator = np.where(pooled_sd > 1e-12, pooled_sd, np.nan)
                smd = (val_stats["mean"] - train_stats["mean"]) / denominator

                for j, feature in enumerate(train_stats["features"]):
                    result_rows.append({
                        "validation_split": split,
                        "class": class_name,
                        "comparison": comparison_name,
                        "feature": feature,
                        "training_rows": train_n,
                        "validation_rows": val_stats["n"],
                        "training_mean": float(train_stats["mean"][j]),
                        "validation_mean": float(val_stats["mean"][j]),
                        "training_zero_rate": float(train_stats["zero_rate"][j]),
                        "validation_zero_rate": float(val_stats["zero_rate"][j]),
                        "smd": float(smd[j]) if np.isfinite(smd[j]) else np.nan,
                        "absolute_smd": float(abs(smd[j])) if np.isfinite(smd[j]) else np.nan,
                    })

    counts = pd.DataFrame(count_rows)
    counts.to_csv(out / "source_class_row_counts.csv", index=False)

    shifts = pd.DataFrame(result_rows)
    shifts.to_csv(out / "source_matched_feature_shifts.csv", index=False)

    top = (
        shifts.sort_values("absolute_smd", ascending=False)
        .groupby(["validation_split", "class", "comparison"], as_index=False, group_keys=False)
        .head(25)
    )
    top.to_csv(out / "source_matched_feature_top25.csv", index=False)

    metadata = {
        "validation_splits": list(VALID),
        "matching_sources": MATCHING_SOURCE,
        "external_splits_accessed": False,
        "classifier_fitted": False,
        "threshold_selected": False,
        "datasets_modified": False,
        "shipped_model_modified": False,
        "feature_reference": "Original training-only reference partition",
        "interpretation": (
            "Compare all-training-source and matching-source feature distributions "
            "within each class. This helps distinguish source mixture effects from "
            "within-source distribution shifts. SMD is descriptive, not causal."
        ),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nCompleted. No classifier was fitted and no external split was read.", flush=True)
    for name in [
        "source_class_row_counts.csv",
        "source_matched_feature_shifts.csv",
        "source_matched_feature_top25.csv",
        "metadata.json",
    ]:
        print("  ", out / name, flush=True)


if __name__ == "__main__":
    main()
