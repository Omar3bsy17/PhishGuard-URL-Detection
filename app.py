"""Local, text-only PhishGuard demonstration. No website is visited."""

from pathlib import Path

import pandas as pd
import streamlit as st
from xgboost.core import XGBoostError

from src.boost import DEFAULT_MODE, MISS_COST
from src.evaluate import LABELS
from src.predict import load_bundle, predict_url

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
MODES = {
    "Minimize cost": "min_cost",
    "Prioritize detection": "high_recall",
    "Review uncertain links": "review",
}
NAMES = {
    "All six test batches": "overall",
    "Internal · PhiUSIIL": "it",
    "Main comparison · DeepURLBench": "external",
    "August · DeepURLBench": "august",
    "January and February · DeepURLBench": "confirm",
    "Additional batch · DeepURLBench": "blind",
    "Separate source · EdgePhish-5G": "other_source",
    "Separate source · Yadav et al.": "fresh",
}


def cutoff(t):
    return f"{t * 100:.1f}"


def checker(bundle):
    t = bundle["thresholds"]
    st.subheader("Check a web address")
    st.write(
        "Paste a complete URL. PhishGuard analyzes the text on this computer without opening the page."
    )
    mode = MODES[
        st.radio(
            "Decision rule",
            list(MODES),
            horizontal=True,
            index=list(MODES.values()).index(DEFAULT_MODE),
        )
    ]
    descriptions = {
        "min_cost": f"Alert at {cutoff(t['min_cost'])}/100. During validation, a missed phishing URL counted as {MISS_COST} false alarms.",
        "high_recall": f"Alert at {cutoff(t['high_recall'])}/100. This lower cutoff aims to catch more phishing and can raise more false alarms.",
        "review": f"Send scores from {cutoff(t['high_recall'])} up to {cutoff(t['low_false_alarms'])} for review. Alert at {cutoff(t['low_false_alarms'])} or above.",
    }
    st.caption(descriptions[mode])
    with st.form("url", clear_on_submit=False):
        url = st.text_input(
            "Web address", placeholder="https://example.org/page", max_chars=4096
        )
        submitted = st.form_submit_button(
            "Analyze URL", type="primary", width="stretch"
        )
    if submitted:
        try:
            with st.spinner("Calculating the score and feature contributions…"):
                r = predict_url(url, mode, bundle)
        except (ValueError, OSError, XGBoostError) as e:
            st.error(str(e))
        else:
            if r["label"] == "Phishing alert":
                st.error(
                    "**Phishing alert** · The score reached the cutoff. Check the source independently."
                )
            elif r["label"] == "Needs review":
                st.warning(
                    "**Needs review** · The model left this link unresolved. Check the source independently."
                )
            else:
                st.info(
                    "**Below alert threshold** · The destination remains unverified."
                )
            a, b = st.columns(2)
            a.metric("Phishing score", f"{r['score'] * 100:.2f} / 100")
            b.metric("Alert threshold", cutoff(r["threshold"]) + " / 100")
            st.caption(
                "PhishGuard compares the full score before rounding. The score measures model output and may differ from the true chance of phishing."
            )
            with st.expander("What influenced this score?"):
                for effect in r["explanation"]["effects"]:
                    st.markdown(
                        f"**{effect['label']}** · {effect['direction'].lower()} the score"
                    )
                    st.caption(
                        f"Value {effect['value']:.4g}   ·   Contribution {effect['effect']:+.3f} log-odds"
                    )
                st.caption(
                    "These are the three strongest contributions for this URL. They describe how the model scored the link. They cannot prove that a site is harmful."
                )
    st.caption(
        "Research demonstration only. False alarms and missed phishing are possible. Keep credentials and private links out of this form."
    )


def change(diff):
    if not diff:
        return "the same number of"
    word = "fewer" if diff < 0 else "more"
    return f"{abs(int(diff)):,} {word}"


def results():
    st.subheader("Held-out results")
    split = NAMES[st.selectbox("Test set", list(NAMES))]
    df = pd.read_csv(RES / "metrics.csv")
    rows = df[df.split.eq(split)].set_index("model")
    r = rows.loc["xgb_min_cost"]
    st.caption(
        f"XGBoost · Minimize cost at {cutoff(r.threshold)}/100   ·   {int(r.rows):,} URLs   ·   {int(r.TP + r.FN):,} phishing   ·   {int(r.TN + r.FP):,} legitimate"
    )
    a, b, c = st.columns(3)
    a.metric("Phishing recall", f"{r.recall:.2%}")
    b.metric("False alarm rate", f"{r.false_alarm_rate:.2%}")
    c.metric("Missed phishing", f"{int(r.FN):,}")
    base = rows.loc["rf_min_cost"]
    st.write(
        f"With both models in Minimize cost mode, XGBoost recorded **{change(r.FP - base.FP)} false alarms** and **{change(r.FN - base.FN)} misses** than the submission Random Forest."
    )
    st.write(
        {
            "overall": "Each test URL counts once. The largest batch, EdgePhish-5G, has a large influence on the total.",
            "it": "All legitimate URLs here are bare homepages. Results can change sharply on ordinary pages with paths.",
            "external": "This combines the August and January–February batches. DeepURLBench also supplied separate training and validation URLs.",
            "other_source": "This dataset was excluded from fitting. The project has used it for previous model comparisons.",
            "fresh": "This source was held out from training. All its retained legitimate examples are homepages.",
        }.get(
            split,
            "This batch uses different URLs from the training and validation partitions of DeepURLBench.",
        )
    )
    st.markdown("#### Compare decision rules")
    table = pd.DataFrame(
        [
            {
                "Model and rule": LABELS[k].replace("Submission RF", "RF"),
                "Cutoff": cutoff(row.threshold),
                "Accuracy": f"{row.accuracy:.2%}",
                "Precision": f"{row.precision:.2%}",
                "Recall": f"{row.recall:.2%}",
                "F1": f"{row.f1:.2%}",
                "False alarms": f"{int(row.FP):,}",
                "Misses": f"{int(row.FN):,}",
                "Cost": f"{int(row.cost):,}",
            }
            for k, row in rows.iterrows()
        ]
    )
    st.html(
        """<style>
      .pg-compare{overflow-x:auto;margin:0 0 4px;border:1px solid #d3e2e9;border-radius:10px}
      .pg-compare table{border:0;border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
      .pg-compare th,.pg-compare td{padding:10px 7px;border:0;border-bottom:1px solid #dfebee;text-align:right;white-space:nowrap}
      .pg-compare th{background:#eaf2f5;color:#38576e;font-size:12px}
      .pg-compare td:first-child,.pg-compare th:first-child{text-align:left;padding-left:12px}
      .pg-compare tr:last-child td{border-bottom:none}
      .pg-compare tbody tr:first-child td{font-weight:650;color:#005e57;background:#e2f4ee}
    </style><div class="pg-compare" tabindex="0" role="region" aria-label="Decision rule comparison">"""
        + table.to_html(index=False, escape=True, border=0)
        + "</div>"
    )
    st.caption(
        "Cost = false alarms + 10 × misses. The previous Random Forest scores come from your submission. The test batches have been used in prior comparisons."
    )
    with st.expander("Confusion matrix and review counts"):
        st.table(
            pd.DataFrame(
                {
                    "Actual class": ["Phishing", "Legitimate"],
                    "Alert": [f"{int(r.TP):,}", f"{int(r.FP):,}"],
                    "Below cutoff": [f"{int(r.FN):,}", f"{int(r.TN):,}"],
                }
            ).set_index("Actual class")
        )
        z = pd.read_csv(RES / "review.csv").set_index("split").loc[split]
        st.write(
            f"If you choose the separate review rule, {int(z.legitimate_review + z.phishing_review):,} URLs need review. These include {int(z.phishing_review):,} phishing URLs. They remain unresolved."
        )
    st.download_button(
        "Download all results",
        data=(RES / "metrics.csv").read_bytes(),
        file_name="PhishGuard_XGBoost_Results.csv",
        mime="text/csv",
    )


def method(cfg):
    st.subheader("How XGBoost scores a link")
    st.markdown(f"""1. The app converts the address to **{cfg["features"]} numbers** describing the hostname, path, query and patterns learned from training URLs.
2. During training, XGBoost adds trees sequentially. Each new tree adjusts the previous prediction. The saved model uses **{cfg["trees"]} trees** with a maximum depth of **{cfg["params"]["max_depth"]}**.
3. The app converts the sum of the tree contributions and starting value to a 0–100 score. In **Minimize cost**, a score of **{cutoff(cfg["thresholds"]["min_cost"])}** or above triggers an alert.""")
    st.markdown("#### How we chose the cutoff")
    st.write(
        "For each of 1,001 possible cutoffs, we counted a false alarm as one unit and a miss as ten. We calculated the cost per URL separately on three validation sets and gave each set equal weight."
    )
    st.image(str(RES / "figures/threshold_cost.png"), width="stretch")
    st.markdown("#### Five-fold comparison")
    st.write(
        "The training pool held 642,672 URLs. The comparison used the same five grouped folds on a 62,696-URL training sample. A separate group of training URLs supplied pattern frequencies within each fold."
    )
    d = pd.read_csv(RES / "comparison.csv")
    st.table(
        pd.DataFrame(
            {
                "Classifier": d.model,
                "Mean phishing F1": d.cv_mean.map("{:.2%}".format),
                "Fold SD": d.cv_sd.map("{:.2%}".format),
            }
        ).set_index("Classifier")
    )
    st.caption(
        "The app reports the best cross-validation setting in each family. The four earlier classifiers use scores supplied with the original project. XGBoost was trained for this version."
    )
    st.caption(
        "No live page, certificate or reputation check takes place. Research use only."
    )
    st.markdown(
        "[XGBoost training](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) · [Decision thresholds](https://scikit-learn.org/stable/modules/classification_threshold.html)"
    )


st.set_page_config(page_title="PhishGuard · XGBoost", page_icon="🛡️", layout="centered")
st.markdown(
    """<style>
.block-container {padding-top: 3.5rem;max-width:56rem;padding-bottom:2rem}
.pg-head{display:flex;align-items:center;gap:14px;margin:.65rem 0 1.3rem}
.pg-mark{color:white;background:#075e59;display:grid;place-items:center;width:49px;height:53px;clip-path:polygon(50% 0,97% 16%,94% 66%,80% 83%,50% 100%,20% 83%,6% 66%,3% 16%);font-weight:760;font-size:17px;letter-spacing:-1px}
.pg-title{font-size:29px;line-height:1.15;font-weight:740;letter-spacing:-1px}
.pg-s{font-size:14px;color:#48667b;margin-top:4px}
[data-testid="stForm"]{background:#fff;padding:1.2rem 1.35rem;border-color:#c9dce2}
[data-testid="stMetricValue"]{font-weight:650;letter-spacing:-1px}
</style><div class="pg-head"><div class="pg-mark">PG</div><div><div class="pg-title">PhishGuard</div>
<div class="pg-s">Offline URL analysis · XGBoost</div></div></div>""",
    unsafe_allow_html=True,
)
try:
    bundle = load_bundle()
except (ValueError, OSError, KeyError, XGBoostError):
    st.error(
        "The app could not verify the saved model and decision rule. Extract a clean copy with its models and results folders."
    )
    st.stop()
page = st.segmented_control(
    "Section",
    ["Check a URL", "Test results", "How it works"],
    default="Check a URL",
    selection_mode="single",
    label_visibility="collapsed",
)
if page == "Test results":
    results()
elif page == "How it works":
    method(bundle["config"])
else:
    checker(bundle)
