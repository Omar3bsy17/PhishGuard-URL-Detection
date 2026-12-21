"""All tests run against the included forest. Example strings are never opened."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.domains import extract_suffix
from src.predict import checked_url, classify, feature_table, load_bundle, predict_url, load_lr_bundle

ROOT = Path(__file__).resolve().parent.parent


def test_cutoffs_and_model():
    b = load_bundle()
    assert len(b["model"].estimators_) == 200
    assert b["model"].n_features_in_ == 148
    assert list(b["model"].classes_) == [0, 1]
    assert len(b["reference"]) == 10
    contents = (ROOT / "results/selection.json").read_bytes()
    assert (
        hashlib.sha256(contents).hexdigest()
        == (ROOT / "results/selection.sha256").read_text().split()[0]
    )
    c = json.loads(contents)
    assert b["thresholds"] == c["thresholds"]
    assert extract_suffix.suffix_list_urls == ()


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        "ftp://example.org",
        "example.org",
        "https://",
        "https://example.org:abc",
        "https://a..b",
        "https://example.org/" + "a" * 2048,
    ],
)
def test_invalid(url):
    with pytest.raises(ValueError):
        checked_url(url)


def test_boundary():
    t = load_bundle()["thresholds"]
    assert classify(0.047999, "review", t) == "Below alert threshold"
    assert classify(0.048, "review", t) == "Needs review"
    assert classify(0.606999, "review", t) == "Needs review"
    assert classify(0.607, "review", t) == "Phishing alert"
    assert classify(0.048, "high_recall", t) == "Phishing alert"
    assert classify(0.107999, "min_cost", t) == "Below alert threshold"
    assert classify(0.108, "min_cost", t) == "Phishing alert"


def test_mean_of_trees():
    b = load_bundle()
    urls = [
        "https://example.org/page",
        "https://docs.github.com/en/get-started",
        "https://www.bbc.co.uk/news/technology",
        "https://support.apple.com",
        "https://example.org/?q=help",
    ]
    x = feature_table(urls, b).to_numpy()
    a = np.mean(
        [tree.predict_proba(x)[:, 0] for tree in b["model"].estimators_], axis=0
    )
    for url, expected in zip(urls, a):
        r = predict_url(url)
        assert abs(r["score"] - expected) < 1e-12
        assert r["label"] == (
            "Phishing alert" if expected >= 0.048 else "Below alert threshold"
        )
        assert r["trees"] == 200
        assert len(r["reasons"]) == 3
    assert len(set(a)) > 1


def test_streamlit_forms():
    t = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not t.exception
    t.text_input[0].set_value("not a url")
    t.button[0].click().run()
    assert t.error and not t.exception and not t.metric
    for mode, title in enumerate(
        ["Prioritize detection", "Minimize cost", "Review uncertain links"]
    ):
        t.radio[0].set_value(title).run()
        u = "https://example.org/page"
        t.text_input[0].set_value(u)
        t.button[0].click().run()
        assert not t.exception
        expected = predict_url(
                u,
                ["high_recall", "min_cost", "review"][mode],
                bundle=load_lr_bundle()
            )
        assert t.metric[0].value == f"{100 * expected['score']:.2f} / 100"
        assert any(
            expected["label"] in v.value for v in [*t.error, *t.info, *t.warning]
        )

