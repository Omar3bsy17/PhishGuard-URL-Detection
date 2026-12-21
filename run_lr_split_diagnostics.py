"""Diagnose PhishGuard training/validation distribution differences.

This script reads only:
  - training.parquet
  - iv.parquet
  - dev.parquet
  - validation.parquet

It does NOT read external/test splits, fit a classifier, select a threshold,
modify datasets, or modify the shipped model. It writes diagnostics to a new
runs/lr-split-diagnostics-* folder.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ROOT, VALID, identify, inputs, groups, part, read, tables

EXPECTED_VALID = ("iv", "dev", "validation")
BATCH_SIZE = 5000


def overlap_count(left, right, column):
    return int(left[column].isin(right[column]).sum())


def feature_statistics(frame, reference):
    """Streaming mean/variance/zero-rate statistics; avoids holding all rows."""
    count = 0
    sums = None
    sums_sq = None
    zero_counts = None
    feature_names = None

    for start in range(0, len(frame), BATCH_SIZE):
        batch = inputs(frame.iloc[start : start + BATCH_SIZE], reference)
        values = batch.to_numpy(dtype=np.float64, copy=False)

        if feature_names is None:
            feature_names = list(batch.columns)
            sums = np.zeros(values.shape[1], dtype=np.float64)
            sums_sq = np.zeros(values.shape[1], dtype=np.float64)
            zero_counts = np.zeros(values.shape[1], dtype=np.int64)

        sums += values.sum(axis=0)
        sums_sq += np.square(values).sum(axis=0)
        zero_counts += np.count_nonzero(values == 0, axis=0)
        count += values.shape[0]

    if count == 0:
        raise ValueError("Cannot calculate feature statistics for an empty split.")

    means = sums / count
    variances = np.maximum(sums_sq / count - np.square(means), 0.0)
    return {
        "n": count,
        "features": feature_names,
        "mean": means,
        "variance": variances,
        "zero_rate": zero_counts / count,
    }


def class_feature_stats(frame, reference):
    result = {}
    for label, label_name in [(0, "phishing"), (1, "legitimate")]:
        subset_frame = frame.loc[frame.label == label].reset_index(drop=True)
        result[label_name] = feature_statistics(subset_frame, reference)
    return result


def main():
    if tuple(VALID) != EXPECTED_VALID:
        raise RuntimeError(
            f"Expected validation splits {EXPECTED_VALID}, found {tuple(VALID)}. "
            "Stop rather than silently changing the study boundaries."
        )

    run_dir = ROOT / "runs" / (
        "lr-split-diagnostics-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    out = run_dir / "results"
    out.mkdir(parents=True, exist_ok=False)

    print("Output folder:", run_dir, flush=True)
    print("Reading training and the three prescribed validation splits only.", flush=True)

    datasets = {}
    for name in ("training", *VALID):
        raw = read(name)
        identified = identify(raw)
        datasets[name] = identified
        print(
            f"  {name}: {len(identified):,} rows; "
            f"phishing={(identified.label == 0).sum():,}; "
            f"legitimate={(identified.label == 1).sum():,}",
            flush=True,
        )

    # Rebuild the exact training-only reference partition used by the project.
    training = datasets["training"]
    fit, reference_rows = part(training, groups(training))
    reference_tables = tables(reference_rows)
    print(
        f"Training fit rows: {len(fit):,}; reference rows: "
        f"{len(reference_rows):,}; building feature-shift diagnostics...",
        flush=True,
    )

    # Overall split summary.
    summary_rows = []
    for name, frame in datasets.items():
        phishing = int((frame.label == 0).sum())
        legitimate = int((frame.label == 1).sum())
        summary_rows.append(
            {
                "split": name,
                "rows": len(frame),
                "phishing_rows_label_0": phishing,
                "legitimate_rows_label_1": legitimate,
                "phishing_prevalence": phishing / len(frame),
                "legitimate_prevalence": legitimate / len(frame),
                "unique_hosts": frame.host.nunique(),
                "unique_parent_domains": frame.domain.nunique(),
                "top_domain": (
                    frame.domain.value_counts().index[0]
                    if len(frame)
                    else ""
                ),
                "top_domain_rows": (
                    int(frame.domain.value_counts().iloc[0])
                    if len(frame)
                    else 0
                ),
                "top_domain_share": (
                    float(frame.domain.value_counts(normalize=True).iloc[0])
                    if len(frame)
                    else 0.0
                ),
            }
        )
    pd.DataFrame(summary_rows).to_csv(out / "split_summary.csv", index=False)

    # Source mix by split and label.
    source_rows = []
    for name, frame in datasets.items():
        counts = (
            frame.groupby(["source", "label"], dropna=False)
            .size()
            .rename("rows")
            .reset_index()
        )
        counts.insert(0, "split", name)
        source_rows.append(counts)
    source_mix = pd.concat(source_rows, ignore_index=True)
    source_mix["class"] = source_mix["label"].map(
        {0: "phishing", 1: "legitimate"}
    )
    source_mix.to_csv(out / "source_class_mix.csv", index=False)

    # Concentration of domains: top 20 domains per split.
    domain_rows = []
    for name, frame in datasets.items():
        counts = frame.domain.value_counts().head(20)
        total = len(frame)
        for rank, (domain, count) in enumerate(counts.items(), start=1):
            domain_rows.append(
                {
                    "split": name,
                    "rank": rank,
                    "domain": domain,
                    "rows": int(count),
                    "share_of_split": float(count / total),
                }
            )
    pd.DataFrame(domain_rows).to_csv(out / "top_domains.csv", index=False)

    # Audit overlap only among training and the three validation splits.
    overlap_rows = []
    key_columns = ["URL", "host", "domain", "vector"]
    names = list(datasets)
    for i, left_name in enumerate(names):
        for right_name in names[i + 1 :]:
            left = datasets[left_name]
            right = datasets[right_name]
            row = {"left_split": left_name, "right_split": right_name}
            for column in key_columns:
                row[f"overlap_{column}"] = overlap_count(left, right, column)
            overlap_rows.append(row)
    pd.DataFrame(overlap_rows).to_csv(out / "overlap_audit.csv", index=False)

    # Compare feature distributions within each class, separating feature shift
    # from changes in phishing/legitimate prevalence.
    print("Summarizing training-fit features by class...", flush=True)
    train_stats = class_feature_stats(fit.reset_index(drop=True), reference_tables)

    shift_rows = []
    for split_name in VALID:
        print(f"  Feature statistics for {split_name}...", flush=True)
        valid_stats = class_feature_stats(
            datasets[split_name].reset_index(drop=True), reference_tables
        )

        for class_name in ("phishing", "legitimate"):
            a = train_stats[class_name]
            b = valid_stats[class_name]
            if a["features"] != b["features"]:
                raise RuntimeError("Feature columns differ between training and validation.")

            pooled_sd = np.sqrt((a["variance"] + b["variance"]) / 2.0)
            denominator = np.where(pooled_sd > 1e-12, pooled_sd, np.nan)
            smd = (b["mean"] - a["mean"]) / denominator

            for j, feature in enumerate(a["features"]):
                shift_rows.append(
                    {
                        "split": split_name,
                        "class": class_name,
                        "feature": feature,
                        "train_mean": float(a["mean"][j]),
                        "validation_mean": float(b["mean"][j]),
                        "train_zero_rate": float(a["zero_rate"][j]),
                        "validation_zero_rate": float(b["zero_rate"][j]),
                        "standardized_mean_difference": (
                            float(smd[j]) if np.isfinite(smd[j]) else np.nan
                        ),
                        "absolute_smd": (
                            float(abs(smd[j])) if np.isfinite(smd[j]) else np.nan
                        ),
                    }
                )

    shifts = pd.DataFrame(shift_rows)
    shifts.to_csv(out / "feature_shift_by_class.csv", index=False)
    top = (
        shifts.sort_values("absolute_smd", ascending=False)
        .groupby(["split", "class"], as_index=False, group_keys=False)
        .head(20)
    )
    top.to_csv(out / "feature_shift_top20.csv", index=False)

    metadata = {
        "validation_splits": list(VALID),
        "external_splits_accessed": False,
        "classifier_fitted": False,
        "threshold_selected": False,
        "datasets_modified": False,
        "shipped_model_modified": False,
        "training_rows": int(len(training)),
        "training_fit_rows": int(len(fit)),
        "training_reference_rows": int(len(reference_rows)),
        "feature_count": int(len(train_stats["phishing"]["features"])),
        "interpretation_note": (
            "Feature shifts are computed separately within phishing and "
            "legitimate classes. Large absolute SMD values indicate feature "
            "distribution differences, not by themselves a causal explanation."
        ),
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\nDiagnostics complete. No model was fitted and no external split was read.", flush=True)
    print("Saved:", out, flush=True)
    for filename in [
        "split_summary.csv",
        "source_class_mix.csv",
        "top_domains.csv",
        "overlap_audit.csv",
        "feature_shift_by_class.csv",
        "feature_shift_top20.csv",
        "metadata.json",
    ]:
        print("  ", filename, flush=True)


if __name__ == "__main__":
    main()
