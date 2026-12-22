"""Monitor newly labeled batches. No URLs are included in the output."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .boost import DEFAULT_MODE, probabilities
from .data import checked, inputs
from .evaluate import metrics
from .predict import checked_url, load_bundle


def monitor(path):
    d = pd.read_csv(path)
    checked({"URL", "label"}.issubset(d) and len(d) > 0, "Use URL and label columns")
    checked(
        set(d.label.unique()) == {0, 1},
        "Include both classes. Phishing = 0, legitimate = 1.",
    )
    try:
        d["URL"] = d.URL.map(checked_url)
    except (TypeError, ValueError) as e:
        raise ValueError(
            "Check the batch for missing or malformed HTTP(S) addresses."
        ) from e
    checked(d.URL.is_unique, "Remove duplicate URLs first")
    b = load_bundle()
    p = probabilities(b["model"], inputs(d, b["reference"]))
    m = metrics(d.label.to_numpy(), p, b["thresholds"][DEFAULT_MODE])
    return dict(model=b["name"], threshold=b["thresholds"][DEFAULT_MODE], **m)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--history", type=Path, default=Path("monitoring.csv"))
    args = parser.parse_args()
    row = monitor(args.csv)
    row["utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    frame = pd.DataFrame([row])
    if args.history.exists():
        history = pd.read_csv(args.history)
        checked(
            list(history) == list(frame),
            "Choose a new history CSV or an existing PhishGuard history",
        )
        prev = history[
            (history.model == row["model"])
            & np.isclose(history.threshold, row["threshold"])
        ]
        if len(prev):
            last = prev.iloc[-1]
            print(
                f"Change in recall {(row['recall'] - last.recall) * 100:+.2f} percentage points"
            )
            print(
                f"Change in false alarm rate {(row['false_alarm_rate'] - last.false_alarm_rate) * 100:+.2f} percentage points"
            )
    frame.to_csv(args.history, index=False, mode="a", header=not args.history.exists())
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
