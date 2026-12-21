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
    if hasattr(model, "named_steps") and "logisticregression" in model.named_steps:
        return logistic_reasons(model, row_df, feature_names)
    return ["No feature-level explanation is available for this model."]


def logistic_reasons(model, row_df, feature_names):
    """Show the largest signed linear contributions toward the phishing class.

    Contributions are in standardized-feature log-odds space; they are descriptive,
    not causal explanations.
    """
    try:
        scaler = model.named_steps["standardscaler"]
        classifier = model.named_steps["logisticregression"]
        scaled = scaler.transform(row_df)
        # sklearn classes are [0, 1]; negative class-1 contributions favor phishing (0).
        contributions = -classifier.coef_[0] * scaled[0]
        order = sorted(range(len(feature_names)), key=lambda i: abs(contributions[i]), reverse=True)[:3]
        reasons = []
        for i in order:
            value = float(contributions[i])
            direction = "supports phishing" if value > 0 else "supports legitimate"
            reasons.append(
                f"{feature_label(feature_names[i])}: {direction} (standardized contribution {value:+.3f})."
            )
        return reasons
    except (KeyError, AttributeError, IndexError, ValueError):
        return ["Logistic Regression scored the URL using its 148 standardized features."]
