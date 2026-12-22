import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.boost import probabilities
from src.data import ROOT, checks, groups, identify, inputs, read
from src.evaluate import metrics
from src.monitor import monitor
from src.predict import load_bundle
from verify_results import verify


def test_cm():
    r = metrics(np.array([0, 0, 1, 1, 1]), np.array([0.3, 0.1, 0.7, 0.4, 0.2]), 0.3)
    assert [r[k] for k in ["TP", "FN", "FP", "TN", "cost"]] == [1, 1, 2, 1, 12]


def test_overlaps():
    a = identify(
        pd.DataFrame(
            {"URL": ["https://www.example.org", "https://help.example.org/page"]}
        )
    )
    assert len(set(groups(a))) == 1
    with pytest.raises(ValueError, match="Overlap"):
        checks(a.iloc[:1], a.iloc[1:], "left", "right")


def test_sample_scores():
    b = load_bundle()
    for name in [
        "it",
        "august",
        "confirm",
        "blind",
        "fresh",
        "other_source",
        "iv",
        "dev",
        "validation",
    ]:
        d = read(name)
        ii = np.linspace(0, len(d) - 1, 45, dtype=int)
        p = probabilities(b["model"], inputs(d.iloc[ii], b["reference"]))
        with np.load(
            ROOT
            / "results"
            / ("validation_scores" if name in ("iv", "dev", "validation") else "scores")
            / f"{name}.npz"
        ) as f:
            np.testing.assert_allclose(p, f["xgboost"][ii], rtol=0, atol=1e-12)


def test_results():
    verify()


def test_monitor(tmp_path):
    f = tmp_path / "labels.csv"
    pd.DataFrame(
        {"URL": ["https://example.com", "https://example.org/page"], "label": [0, 1]}
    ).to_csv(f, index=False)
    assert monitor(f)["rows"] == 2
    assert monitor(f)["threshold"] == load_bundle()["thresholds"]["min_cost"]


def test_ui_navigation():
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=50).run()
    for page in ["Test results", "How it works", "Check a URL"]:
        a.segmented_control[0].set_value(page).run()
        assert not a.exception
        if page == "Test results":
            for choice in a.selectbox[0].options:
                a.selectbox[0].set_value(choice).run()
                assert not a.exception and len(a.metric) == 3


def test_select_using_validation_only():
    from src.data import VALID
    from src.selection import costs

    labels = np.array([0, 1, 0, 1])
    p = np.array([0.90, 0.75, 0.80, 0.78])
    samples = {k: (labels, p) for k in VALID}
    limits = {k: 0 for k in VALID}
    logs, thresholds, value = costs("test", samples, limits)
    assert value == 0 and thresholds["min_cost"] == 0.781
    assert len(logs) == 3003
    with pytest.raises(ValueError):
        costs("test", dict(samples, it=(labels, p)), limits)


def test_fit_orientation_and_common_score():
    from src.boost import fit_model

    # Pure feature groups with opposite source labels catch an accidental label reversal.
    d = pd.DataFrame({"marker": np.repeat([0.0, 1.0], 128)})
    source_labels = np.repeat([0, 1], 128)
    m = fit_model("XGB-4", d, source_labels, 1)
    p = probabilities(m, d)
    assert p[0] > 0.90 and p[-1] < 0.10


def test_results_ui_default_matches_current_model():
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    a.segmented_control[0].set_value("Test results").run()
    assert not a.exception
    d = pd.read_csv(ROOT / "results/metrics.csv")
    row = d[(d.split == "overall") & (d.model == "xgb_min_cost")].iloc[0]
    assert a.metric[0].value == f"{row.recall:.2%}"
    assert a.metric[1].value == f"{row.false_alarm_rate:.2%}"
    assert a.metric[2].value == f"{row.FN:,}"
