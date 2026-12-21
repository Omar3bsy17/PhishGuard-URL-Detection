import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.data import ROOT, checks, groups, identify, inputs, read
from src.evaluate import metrics
from src.monitor import monitor
from src.predict import load_bundle
from src.selection import probabilities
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
    for name in ["it", "august", "fresh", "other_source"]:
        d = read(name)
        ii = np.linspace(0, len(d) - 1, 45, dtype=int)
        p = probabilities(b["model"], inputs(d.iloc[ii], b["reference"]))
        with np.load(ROOT / "results" / "scores" / f"{name}.npz") as f:
            np.testing.assert_allclose(p, f["submission"][ii], rtol=0, atol=1e-12)


def test_results():
    verify()


def test_monitor(tmp_path):
    f = tmp_path / "labels.csv"
    pd.DataFrame(
        {"URL": ["https://example.com", "https://example.org/page"], "label": [0, 1]}
    ).to_csv(f, index=False)
    assert monitor(f)["rows"] == 2


def test_ui_navigation():
    a = AppTest.from_file(str(ROOT / "app.py"), default_timeout=50).run()
    for page in ["Test results", "How it works", "Check a URL"]:
        a.segmented_control[0].set_value(page).run()
        assert not a.exception
        if page == "Test results":
            for choice in a.selectbox[0].options:
                a.selectbox[0].set_value(choice).run()
                assert not a.exception and len(a.metric) == 3
