"""Local TreeSHAP explanations from the same boosted trees that scored the URL."""

import numpy as np
import xgboost as xgb

_NAMES = {
    "is_ip": "IP address as hostname",
    "is_https": "HTTPS",
    "url_length": "URL length",
    "domain_length": "Hostname length",
    "path_length": "Path length",
    "has_port": "Explicit port",
    "has_www": "www prefix",
    "suffix_log_ratio": "Domain suffix pattern",
    "path_depth": "Path depth",
    "host_digits": "Digits in hostname",
    "name_entropy": "Domain name character diversity",
    "path_entropy": "Path character diversity",
    "query_len": "Query length",
}
_GROUPS = {
    "domain_triples": "Three-character domain patterns",
    "host_fives": "Five-character hostname patterns",
    "path_fives": "Five-character path patterns",
    "host_grams": "Three-character hostname patterns",
    "path_grams": "Three-character path patterns",
    "host_terms": "Hostname words",
    "path_terms": "Path words",
    "initial_folder": "First folder",
    "file_type": "File extension",
}


def feature_label(name):
    if name.startswith("host_count_"):
        return f"Occurrences of '{name[-1]}' in the hostname"
    for prefix, text in _GROUPS.items():
        if name.startswith(prefix + "_"):
            measure = name[len(prefix) + 1 :].replace("_", " ")
            return f"{text} ({measure})"
    return _NAMES.get(name, name.replace("_", " ").capitalize())


def contributions(model, row):
    if len(row) != 1:
        raise ValueError("An explanation requires a single URL")
    booster = model.get_booster()
    dm = xgb.DMatrix(row, nthread=1)
    values = booster.predict(dm, pred_contribs=True)[0].astype(np.float64)
    # The final column is the expected margin, not an extra input.
    return values[:-1], float(values[-1])


def explain(model, row, top=3):
    effect, base = contributions(model, row)
    details = []
    for j in np.argsort(-np.abs(effect), kind="stable")[:top]:
        if not effect[j]:
            continue
        name = row.columns[j]
        details.append(
            {
                "name": name,
                "label": feature_label(name),
                "value": float(row.iat[0, j]),
                "effect": float(effect[j]),
                "direction": "Raised" if effect[j] > 0 else "Lowered",
            }
        )
    return {"base": base, "raw_margin": float(base + effect.sum()), "effects": details}
