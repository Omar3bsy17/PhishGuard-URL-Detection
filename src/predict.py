"""Score a URL offline with the PhishGuard XGBoost model. No browser requests."""

import gzip
import json
from functools import lru_cache
from hashlib import sha256
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import xgboost as xgb

from .boost import DEFAULT_MODE, MISS_COST, probabilities
from .context_signals import context, context_cols
from .domains import normalize_host, parent_domain
from .explainability import explain
from .feature_extraction import FEATURE_ORDER, extract_features, hostname_of
from .url_signals import columns, values

ROOT = Path(__file__).resolve().parents[1]
FEATURES = FEATURE_ORDER + columns + context_cols


def file_hash(path):
    with Path(path).open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


@lru_cache(maxsize=3)
def load_bundle(root=ROOT):
    """Check the matching model, ordered feature names, reference and decision rule."""
    root = Path(root)
    folder = root / "models"
    record = root / "results" / "selection.json"
    if file_hash(record) != record.with_suffix(".sha256").read_text().strip():
        raise ValueError("The selection record has changed. Extract a clean copy.")
    cfg = json.loads(record.read_text(encoding="utf-8"))
    for name in ["xgboost.ubj", "reference.json.gz"]:
        if file_hash(folder / name) != cfg["sha256"][name]:
            raise ValueError("The trained model or reference data has changed.")
    model = xgb.XGBClassifier(n_jobs=1)
    model.load_model(folder / "xgboost.ubj")
    model.set_params(n_jobs=1)
    with gzip.open(folder / "reference.json.gz", "rt", encoding="utf-8") as f:
        reference = json.load(f)
    t = cfg["thresholds"]
    if not (
        model.get_booster().feature_names == FEATURES == cfg["feature_order"]
        and model.get_booster().num_boosted_rounds() == cfg["trees"]
        and len(reference) == 10
        and cfg["source_phishing_label"] == 0
        and cfg["booster_phishing_label"] == 1
        and cfg["default_mode"] == DEFAULT_MODE
        and cfg["cost_ratio"] == MISS_COST
        and 0 <= t["high_recall"] <= t["min_cost"] <= 1
        and t["high_recall"] < t["low_false_alarms"] <= 1
    ):
        raise ValueError("Model, features and thresholds must belong to the same run.")
    return {
        "model": model,
        "reference": reference,
        "features": FEATURES,
        "name": cfg["selected"],
        "thresholds": t,
        "config": cfg,
    }


def checked_url(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a complete web address with http:// or https://.")
    url = text.strip()
    if len(url) > 2048:
        raise ValueError("Enter a URL with at most 2,048 characters.")
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url) or chr(92) in url:
        raise ValueError(
            "Remove spaces, control characters and backslashes from the address."
        )
    try:
        p = urlparse(url)
        host = normalize_host(p.hostname or "")
        _ = p.port
    except (ValueError, UnicodeError) as exc:
        raise ValueError("Check the spelling of the hostname and port.") from exc
    if p.scheme.lower() not in {"http", "https"} or not p.netloc or not host:
        raise ValueError("Enter a complete web address with http:// or https://.")
    try:
        ip_address(host)
    except ValueError:
        if (
            not host.isascii()
            or len(host) > 253
            or "." not in host
            or any(
                not s
                or len(s) > 63
                or s.startswith("-")
                or s.endswith("-")
                or not s.replace("-", "").isalnum()
                for s in host.split(".")
            )
        ):
            raise ValueError(
                "Check that the address has a valid hostname or IP address."
            )
    return url


def feature_row(url, bundle):
    ref = bundle["reference"]
    host = normalize_host(hostname_of(url))
    parent = parent_domain(host)
    r = extract_features(url)
    return (
        [r[k] for k in FEATURE_ORDER]
        + values(url, host, parent, ref[:5])
        + context(url, host, parent, ref[5:])
    )


def feature_table(urls, bundle):
    return pd.DataFrame(
        [feature_row(url, bundle) for url in urls], columns=FEATURES, dtype=np.float32
    )


def classify(score, mode, thresholds):
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Expected a finite score from 0 to 1")
    if mode == "review":
        if score >= thresholds["low_false_alarms"]:
            return "Phishing alert"
        if score >= thresholds["high_recall"]:
            return "Needs review"
        return "Below alert threshold"
    if mode not in {"high_recall", "min_cost"}:
        raise ValueError("Choose an available detection mode.")
    return "Phishing alert" if score >= thresholds[mode] else "Below alert threshold"


def predict_url(url, mode=DEFAULT_MODE, bundle=None):
    url = checked_url(url)
    b = load_bundle() if bundle is None else bundle
    model = b["model"]
    row = feature_table([url], b)
    score = float(probabilities(model, row)[0])
    verdict = classify(score, mode, b["thresholds"])
    details = explain(model, row)
    return {
        "label": verdict,
        "score": score,
        "mode": mode,
        "threshold": b["thresholds"]["low_false_alarms" if mode == "review" else mode],
        "explanation": details,
        "trees": model.get_booster().num_boosted_rounds(),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument(
        "--mode", choices=("min_cost", "high_recall", "review"), default=DEFAULT_MODE
    )
    parser.add_argument(
        "--run", type=Path, default=ROOT, help="Folder containing models/ and results/"
    )
    args = parser.parse_args()
    try:
        result = predict_url(args.url, args.mode, load_bundle(args.run))
    except (ValueError, OSError) as e:
        parser.error(str(e))
    print(
        f"{result['label']} | {100 * result['score']:.4f}/100 | {args.mode} alert at {result['threshold'] * 100:.1f}/100"
    )
    for reason in result["explanation"]["effects"]:
        print(
            f"{reason['label']} | {reason['direction']} the raw phishing score ({reason['effect']:+.3f} log-odds)"
        )
