"""Package the validated LR C10 candidate for the PhishGuard app.
Run from the project root after the LR validation script has completed.
"""
from pathlib import Path
from hashlib import sha256
import joblib

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
MODEL_DIR = ROOT / "models"
FEATURES_COUNT = 148

candidates = sorted(
    (p for p in RUNS.glob("lr-validation-*") if (p / "models" / "LR_L2_balanced_C10.joblib").is_file()),
    key=lambda p: p.stat().st_mtime,
)
if not candidates:
    raise SystemExit("No saved LR_L2_balanced_C10.joblib found in runs/lr-validation-*.")
source = candidates[-1] / "models" / "LR_L2_balanced_C10.joblib"
b = joblib.load(source)
model = b.get("model")
features = b.get("features")
if len(features or []) != FEATURES_COUNT:
    raise SystemExit(f"Expected {FEATURES_COUNT} features; found {len(features or [])}.")
if not hasattr(model, "named_steps") or not {"standardscaler", "logisticregression"}.issubset(model.named_steps):
    raise SystemExit("Candidate is not the expected StandardScaler + LogisticRegression pipeline.")
clf = model.named_steps["logisticregression"]
if set(clf.classes_) != {0, 1} or int(max(clf.n_iter_)) >= clf.max_iter:
    raise SystemExit("Candidate classes or convergence check failed.")
validation_thresholds = b.get("validation_thresholds", {})
required = {"recall_at_least_95pct_all_splits", "fpr_at_most_5pct_all_splits", "minimum_cost_fp_plus_10fn"}
if not required.issubset(validation_thresholds) or any(validation_thresholds[k] is None for k in required):
    raise SystemExit("Required validation thresholds are missing; refusing to package model.")

# Map the measured validation policies to the existing app's three decision modes.
package = {
    "model": model,
    "reference": b["reference"],
    "features": features,
    "name": "Logistic Regression (L2, C=10, class_weight=balanced)",
    "thresholds": {
        "high_recall": float(validation_thresholds["recall_at_least_95pct_all_splits"]),
        "low_false_alarms": float(validation_thresholds["fpr_at_most_5pct_all_splits"]),
        "min_cost": float(validation_thresholds["minimum_cost_fp_plus_10fn"]),
    },
    "validation_thresholds": validation_thresholds,
    "threshold_policy_note": "Thresholds were selected on validation splits; they are not guarantees on future data.",
}
MODEL_DIR.mkdir(exist_ok=True)
destination = MODEL_DIR / "logistic_regression.joblib"
joblib.dump(package, destination, compress=("lzma", 2), protocol=5)
h = sha256()
with destination.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
destination.with_suffix(".sha256").write_text(h.hexdigest() + "\n", encoding="ascii")
print(f"Packaged: {destination}")
print(f"Source:   {source}")
print(f"Features: {len(features)}")
print(f"Thresholds: {package['thresholds']}")
print("Original forest.joblib was not modified.")
