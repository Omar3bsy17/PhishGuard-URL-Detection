"""Describe checks actually used by the fitted trees for the submitted URL."""

from collections import Counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def feature_label(name):
    if name.startswith("host_count_"):
        return f"Occurrences of '{name[-1]}' in the hostname"
    return {
        "is_ip": "Hostname is an IP address",
        "is_https": "Uses HTTPS",
        "url_length": "URL length",
        "domain_length": "Hostname length",
        "path_length": "Path length",
        "has_port": "Explicit port",
    }.get(name, name.replace("_", " ").capitalize())


def forest_reasons(model, row_df, feature_names):
    # Each tree counts at most once per feature, even if its path splits on
    # that feature multiple times. Frequency shows usage, not the direction of a vote.
    row = row_df.to_numpy()
    counts = Counter()
    for tree in model.estimators_:
        visited = tree.decision_path(row).indices
        used = {int(i) for i in tree.tree_.feature[visited] if i >= 0}
        counts.update(sorted(used))
    reasons = []
    for i, count in counts.most_common(3):
        name = feature_names[i]
        value = row[0, i]
        if name in {"is_ip", "is_https", "has_port"}:
            value = "yes" if value else "no"
        reasons.append(
            f"{feature_label(name)} = {value if isinstance(value, str) else format(value, '.4g')}. Checked by {count} of {len(model.estimators_)} trees."
        )
    return reasons


def tree_path_reasons(tree_model, row_df, feature_names):
    tree = tree_model.tree_
    reasons = []
    for node in tree_model.decision_path(row_df).indices:
        feature = tree.feature[node]
        if feature < 0:
            continue
        value = row_df.iloc[0, feature]
        threshold = tree.threshold[node]
        op = "<=" if value <= threshold else ">"
        reasons.append(f"{feature_names[feature]} = {value:g} ({op} {threshold:.2f})")
    return reasons


def explain(model, row_df, feature_names):
    if isinstance(model, RandomForestClassifier):
        return forest_reasons(model, row_df, feature_names)
    if isinstance(model, DecisionTreeClassifier):
        return tree_path_reasons(model, row_df, feature_names)
    return ["Tree checks are available for the Random Forest and Decision Tree models."]
