"""Train a new PhishGuard XGBoost run without overwriting the app's saved model."""

import argparse
import gc
import json
import os
from datetime import datetime

import pandas as pd

from .boost import fit_model
from .compare import compare
from .data import (
    ROOT,
    VALID,
    audit,
    checked,
    checks,
    groups,
    identify,
    inputs,
    part,
    read,
    sha,
    tables,
)
from .evaluate import benchmark
from .predict import load_bundle
from .selection import choose_key, lock, save_model


def validate_files():
    expected = json.loads((ROOT / "data" / "checksums.json").read_text())
    for rel, signature in expected.items():
        checked(sha(ROOT / "data" / rel) == signature, "Check data file " + rel)


def prepare(train, out):
    fit, ref = part(train, groups(train))
    log = checks(fit, ref, "booster fit", "reference")
    pd.DataFrame([log]).to_csv(out / "ref_overlap.csv", index=False)
    checked(len(ref) == 188204 and len(fit) == 454468, "Unexpected training sizes")
    print("Reference rows", len(ref), "classifier rows", len(fit), flush=True)
    w = tables(ref)
    return w, inputs(fit, w), fit.label.to_numpy(), groups(fit)


def train_model(out, x, y, ref, valid, jobs):
    key = choose_key(out)
    print("Cross-validation selected", key, flush=True)
    model = fit_model(key, x, y, jobs)
    cfg = lock(out, key, model, ref, valid, jobs)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument(
        "--refit-only",
        action="store_true",
        help="Rebuild the frozen settings on training data and compare every tree",
    )
    parser.add_argument(
        "--rerun-baselines",
        action="store_true",
        help="Recompute the four historical CV families as well (slower)",
    )
    parser.add_argument(
        "--confirm-cv",
        action="store_true",
        help="Also run five full folds on the classifier rows",
    )
    args = parser.parse_args()
    if args.jobs < 1 or args.refit_only and (args.rerun_baselines or args.confirm_cv):
        parser.error("Use a positive --jobs count. Run --refit-only on its own.")
    work = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = work / "results"
    out.mkdir(parents=True)
    print("Writing a separate run in", work, flush=True)
    validate_files()
    if not args.refit_only:
        print("Checking group boundaries", flush=True)
        audit(out)
    d = identify(read("training"))
    if not args.refit_only:
        compare(d, out, args.jobs, args.rerun_baselines)
    ref, x, y, g = prepare(d, out)
    del d
    if args.refit_only:
        supplied = load_bundle()
        model = fit_model(supplied["name"], x, y, args.jobs)
        model_ref = json.loads(json.dumps(ref))
        checked(model_ref == supplied["reference"], "Frequency tables differ")
        checked(
            model.get_booster().get_dump(dump_format="json")
            == supplied["model"].get_booster().get_dump(dump_format="json"),
            "Tree structure or leaf values differ",
        )
        save_model(work / "models", model, ref)
        print(
            "All boosted trees and training-only tables match. No policy was retuned."
        )
        return
    valid = {}
    for name in VALID:
        batch = read(name)
        valid[name] = (batch.label.to_numpy(), inputs(batch, ref))
    cfg = train_model(out, x, y, ref, valid, args.jobs)
    del valid
    if args.confirm_cv:
        from .confirmation import confirmation

        confirmation(x, y, g, cfg["selected"], out, args.jobs)
    del ref, x, y, g
    gc.collect()
    table = benchmark(out, load_bundle(work))
    print(table[table.model == "xgb_min_cost"].to_string(index=False))
    from .figures import draw

    draw(out)
    print("Complete. The app still uses the original packaged XGBoost run.", flush=True)


if __name__ == "__main__":
    main()
