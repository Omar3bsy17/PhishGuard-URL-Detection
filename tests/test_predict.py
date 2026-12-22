"""Check the submitted model offline, including all three policy boundaries."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import xgboost as xgb
from scipy.special import expit
from streamlit.testing.v1 import AppTest

from src.boost import DEFAULT_MODE, probabilities
from src.domains import extract_suffix
from src.predict import (
    FEATURES,
    checked_url,
    classify,
    feature_table,
    load_bundle,
    predict_url,
)

ROOT = Path(__file__).resolve().parent.parent


def test_cutoffs_and_model():
    b = load_bundle()
    m = b["model"]
    assert isinstance(m, xgb.XGBClassifier)
    assert m.get_booster().num_boosted_rounds() == 350
    assert m.n_features_in_ == 148 and list(m.feature_names_in_) == FEATURES
    assert list(m.classes_) == [0, 1]
    assert len(b["reference"]) == 10
    c = json.loads((ROOT / "results/selection.json").read_text())
    assert b["thresholds"] == c["thresholds"]
    assert DEFAULT_MODE == c["default_mode"] == "min_cost"
    assert c["booster_phishing_label"] == 1 and c["source_phishing_label"] == 0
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
        "https://bad host.com",
        "http://example.org:65600",
    ],
)
def test_invalid(url):
    with pytest.raises(ValueError):
        checked_url(url)


def test_boundary():
    t = load_bundle()["thresholds"]
    assert 0 < t["high_recall"] < t["min_cost"] < t["low_false_alarms"] < 1
    for mode in ("high_recall", "min_cost"):
        assert classify(np.nextafter(t[mode], 0), mode, t) == "Below alert threshold"
        assert classify(t[mode], mode, t) == "Phishing alert"
    assert (
        classify(np.nextafter(t["high_recall"], 0), "review", t)
        == "Below alert threshold"
    )
    assert classify(t["high_recall"], "review", t) == "Needs review"
    assert (
        classify(np.nextafter(t["low_false_alarms"], 0), "review", t) == "Needs review"
    )
    assert classify(t["low_false_alarms"], "review", t) == "Phishing alert"
    for bad in [-0.1, 1.2, np.nan, np.inf]:
        with pytest.raises(ValueError):
            classify(bad, "min_cost", t)
    with pytest.raises(ValueError):
        classify(0.5, "missing", t)


def test_booster_margin_and_local_explanations():
    b = load_bundle()
    urls = [
        "https://example.org/page",
        "https://docs.github.com/en/get-started",
        "https://www.bbc.co.uk/news/technology",
        "https://support.apple.com",
        "https://example.org/?q=help",
    ]
    x = feature_table(urls, b)
    booster = b["model"].get_booster()
    dm = xgb.DMatrix(x, nthread=1)
    pred = booster.predict(dm)
    raw = booster.predict(dm, output_margin=True)
    np.testing.assert_allclose(expit(raw), pred, rtol=1e-6)
    np.testing.assert_array_equal(probabilities(b["model"], x), pred)
    for url, expected, margin in zip(urls, pred, raw):
        r = predict_url(url)
        assert r["score"] == float(expected)
        assert r["mode"] == "min_cost"
        assert r["label"] == classify(float(expected), "min_cost", b["thresholds"])
        assert r["trees"] == 350
        assert len(r["explanation"]["effects"]) == 3
        assert abs(r["explanation"]["raw_margin"] - margin) < 1e-4
        assert predict_url(url, "high_recall")["score"] == r["score"]
    assert len(set(pred)) > 1


def test_tampered_model_fails_before_inference(tmp_path):
    (tmp_path / "results").mkdir()
    for name in ("selection.json", "selection.sha256"):
        shutil.copy(ROOT / "results" / name, tmp_path / "results" / name)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/xgboost.ubj").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="changed"):
        load_bundle(tmp_path)


def test_streamlit_forms():
    t = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
    assert not t.exception and t.radio[0].value == "Minimize cost"
    t.text_input[0].set_value("not a url")
    t.button[0].click().run()
    assert t.error and not t.exception and not t.metric
    for title, mode in [
        ("Minimize cost", "min_cost"),
        ("Prioritize detection", "high_recall"),
        ("Review uncertain links", "review"),
    ]:
        t.radio[0].set_value(title).run()
        u = "https://example.org/page"
        t.text_input[0].set_value(u)
        t.button[0].click().run()
        assert not t.exception
        expected = predict_url(u, mode)
        assert t.metric[0].value == f"{100 * expected['score']:.2f} / 100"
        assert t.metric[1].value == f"{100 * expected['threshold']:.1f} / 100"
        assert any(
            expected["label"] in v.value for v in [*t.error, *t.info, *t.warning]
        )
