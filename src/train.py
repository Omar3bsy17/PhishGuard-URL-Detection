"""Reproduce the PhishGuard study from the included data, with no network access."""

import argparse
import gc
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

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
from .predict import FEATURES, load_bundle
from .selection import fit_model, select


def prepare(train):
    fit, ref = part(train, groups(train))
    log = checks(fit, ref, "forest fit", "reference")
    checked(len(ref) == 188204 and len(fit) == 454468, "Unexpected training sizes")
    print("Training-only reference rows", len(ref), "forest rows", len(fit), flush=True)
    w = tables(ref)
    return w, inputs(fit, w), fit.label.to_numpy(dtype=int), log


def save_model(b, path):
    joblib.dump(b, path, compress=("lzma", 2), protocol=5)
    path.with_suffix(".sha256").write_text(sha(path) + "\n")


def validate_files():
    expected = json.loads((ROOT / "data" / "checksums.json").read_text())
    for rel, signature in expected.items():
        checked(sha(ROOT / "data" / rel) == signature, "Check data file " + rel)


def signature(model):
    import hashlib

    h = hashlib.sha256()
    for t in model.estimators_:
        tr = t.tree_
        for values in (
            tr.children_left,
            tr.children_right,
            tr.feature,
            tr.threshold,
            tr.value,
        ):
            h.update(values.tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel tree workers",
    )
    parser.add_argument(
        "--refit-only",
        action="store_true",
        help="Rebuild frozen forest and compare all trees without reading held-out labels",
    )
    parser.add_argument(
        "--confirm-cv",
        action="store_true",
        help="Run the supplementary five-fold forest check on all classifier rows",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Choose at least one worker")
    work = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = work / "results"
    out.mkdir(parents=True)
    print("Writing a separate run in", work, flush=True)
    validate_files()
    if not args.refit_only:
        print("Checking all data boundaries before fitting", flush=True)
        audit(out)
    d = identify(read("training"))
    if not args.refit_only:
        compare(d, out, args.jobs)
    w, x, y, log = prepare(d)
    pd.DataFrame([log]).to_csv(out / "ref_overlap.csv", index=False)
    if args.refit_only:
        cfg = json.loads((ROOT / "results" / "selection.json").read_text())
        model = fit_model(cfg["selected"], x, y, args.jobs)
        model.n_jobs = 1
        supplied = load_bundle()
        checked(w == supplied["reference"], "Frequency tables differ")
        checked(
            signature(model) == signature(supplied["model"]),
            "Tree structure or leaf values differ",
        )
        print("All 200 trees and training-only frequency tables match.", flush=True)
        b = {
            "model": model,
            "reference": w,
            "features": FEATURES,
            "name": cfg["selected"],
            "thresholds": cfg["thresholds"],
        }
        save_model(b, work / "forest.joblib")
    else:
        valid = {}
        for name in VALID:
            batch = read(name)
            valid[name] = (batch.label.to_numpy(), inputs(batch, w))
        with tempfile.TemporaryDirectory(dir=work) as temp:
            b = select(out, Path(temp), w, x, y, valid, args.jobs)
        del valid
        save_model(b, work / "forest.joblib")
    if args.confirm_cv:
        from .confirmation import confirmation

        fit, _ = part(d, groups(d))
        confirmation(x, y, groups(fit), b["name"], out, args.jobs)
    if args.refit_only:
        return
    del w, x, y, d
    gc.collect()
    table = benchmark(out, b, args.jobs)
    print(table[table.model == "submission"].to_string(index=False))
    from .figures import draw

    draw(out)
    print("Run complete. Supplied app model unchanged.", flush=True)


if __name__ == "__main__":
    main()
