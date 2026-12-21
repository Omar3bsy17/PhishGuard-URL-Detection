"""URL-only feature extraction.

Features are recomputed from the raw URL string, never taken from the
dataset's precomputed columns. Training and inference both call
extract_features(), so they are guaranteed to use identical definitions.
"""

import ipaddress
import re
from string import ascii_lowercase
from urllib.parse import urlparse

import pandas as pd

# Column order used for training AND prediction. Do not change without retraining.
FEATURE_ORDER = [
    "url_length",
    "is_https",
    "digit_count",
    "letter_count",
    "dot_count",
    "hyphen_count",
    "at_count",
    "qmark_count",
    "equal_count",
    "amp_count",
    "slash_count",
    "subdomain_count",
    "is_ip",
    "domain_length",
    "path_length",
    "has_port",
    "special_char_count",
] + [f"host_count_{letter}" for letter in ascii_lowercase]


def _parse(url: str):
    url = url.strip()
    return urlparse(url if "://" in url else "http://" + url)


def extract_features(url: str) -> dict:
    url = str(url).strip()
    parsed = _parse(url)
    host = parsed.hostname or ""

    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0

    parts = host.split(".") if host else []
    try:
        has_port = int(parsed.port is not None)
    except ValueError:  # malformed port such as "host:abc"
        has_port = 1

    return {
        "url_length": len(url),
        "is_https": int(parsed.scheme.lower() == "https"),
        "digit_count": sum(c.isdigit() for c in url),
        "letter_count": sum(c.isalpha() for c in url),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "at_count": url.count("@"),
        "qmark_count": url.count("?"),
        "equal_count": url.count("="),
        "amp_count": url.count("&"),
        "slash_count": url.count("/"),
        "subdomain_count": max(len(parts) - 2, 0) if not is_ip else 0,
        "is_ip": is_ip,
        "domain_length": len(host),
        "path_length": len(parsed.path),
        "has_port": has_port,
        "special_char_count": len(re.findall(r"[^a-zA-Z0-9]", url)),
        **{f"host_count_{letter}": host.count(letter) for letter in ascii_lowercase},
    }


def model_inputs(urls):
    """Build the same numeric columns for batch evaluation and the app."""
    return pd.DataFrame(
        (extract_features(url) for url in urls), columns=FEATURE_ORDER, dtype="int32"
    )


def hostname_of(url: str) -> str:
    """Used for domain-grouped splitting (leakage experiment)."""
    return _parse(str(url)).hostname or ""
