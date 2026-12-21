"""Score a URL offline with the PhishGuard Random Forest. No browser requests."""

from functools import lru_cache
from hashlib import sha256
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from .context_signals import context, context_cols
from .domains import normalize_host, parent_domain
from .explainability import explain, forest_reasons
from .feature_extraction import FEATURE_ORDER, extract_features, hostname_of
from .url_signals import columns, values

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "forest.joblib"
FEATURES = FEATURE_ORDER + columns + context_cols
LR_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "logistic_regression.joblib"


@lru_cache(maxsize=1)
def load_bundle(path=MODEL_PATH):
    """Only open this package's trusted model. A mismatch signals a damaged or changed file."""
    path = Path(path)
    expected = path.with_suffix(".sha256").read_text().strip()
    with path.open("rb") as f:
        digest = sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("The model file changed. Extract a clean copy of the ZIP.")
        f.seek(0)
        b = joblib.load(f)
    m = b["model"]
    if (
        not isinstance(m, RandomForestClassifier)
        or len(m.estimators_) != 200
        or b["features"] != FEATURES
        or list(m.feature_names_in_) != FEATURES
    ):
        raise ValueError("The saved forest and feature definitions do not match.")
    return b



@lru_cache(maxsize=1)
def load_lr_bundle(path=LR_MODEL_PATH):
    """Load and verify the separately packaged Logistic Regression model."""
    path = Path(path)
    expected = path.with_suffix(".sha256").read_text(encoding="utf-8").strip()
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("The Logistic Regression model checksum does not match.")
        f.seek(0)
        b = joblib.load(f)
    model = b.get("model")
    if (
        not isinstance(model, Pipeline)
        or list(b.get("features", [])) != FEATURES
        or not {"standardscaler", "logisticregression"}.issubset(model.named_steps)
        or getattr(model.named_steps["logisticregression"], "n_features_in_", None) != len(FEATURES)
        or set(model.named_steps["logisticregression"].classes_) != {0, 1}
        or set(b.get("thresholds", {})) != {"high_recall", "low_false_alarms", "min_cost"}
    ):
        raise ValueError("The saved Logistic Regression model or feature schema is invalid.")
    return b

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
    if mode == "review":
        if score >= thresholds["low_false_alarms"]:
            return "Phishing alert"
        if score >= thresholds["high_recall"]:
            return "Needs review"
        return "Below alert threshold"
    if mode not in {"high_recall", "min_cost"}:
        raise ValueError("Choose an available detection mode.")
    return "Phishing alert" if score >= thresholds[mode] else "Below alert threshold"


def predict_url(url, mode="high_recall", bundle=None):
    url = checked_url(url)
    b = load_bundle() if bundle is None else bundle
    m = b["model"]
    row = feature_table([url], b)
    score = float(m.predict_proba(row)[0, list(m.classes_).index(0)])
    return {
        "label": classify(score, mode, b["thresholds"]),
        "score": score,
        "reasons": explain(m, row, b["features"]),
        "trees": len(m.estimators_) if hasattr(m, "estimators_") else None,
        "model_name": b.get("name", "Random Forest"),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    args = parser.parse_args()
    try:
        result = predict_url(args.url)
    except ValueError as e:
        parser.error(str(e))
    print(result["label"], round(100 * result["score"], 3), "/ 100")
    for reason in result["reasons"]:
        print(reason)
