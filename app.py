"""PhishGuard runs entirely on this computer after dependency installation."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.known_hosts import is_known_official
from src.predict import load_lr_bundle, predict_url

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
lr_bundle = load_lr_bundle()
t = lr_bundle["thresholds"]
pct = lambda x: f"{100 * x:.1f}"

st.set_page_config(page_title="PhishGuard", page_icon="🛡️", layout="centered")
st.markdown(
    """<style>
.block-container {padding-top: 2.75rem;max-width: 55rem;}
.pg-head{display:flex;align-items:center;gap:14px;margin:0.7rem 0 1.25rem}
.pg-mark{background:#006A65;color:white;font-weight:700;font-size:20px;letter-spacing:-1px;padding:10px 13px;border-radius:15px}
.pg-title{font-size:29px;line-height:1.15;font-weight:740;letter-spacing:-1px}
.pg-s{font-size:14px;color:#50687C;margin-top:3px}
[data-testid="stForm"]{background:#fff;padding:1.35rem;border-color:#cfdee6}
[data-testid="stMetricValue"]{font-weight:650;letter-spacing:-1px}
</style><div class="pg-head"><div class="pg-mark">PG</div><div><div class="pg-title">PhishGuard</div>
<div class="pg-s">Offline URL analysis · Logistic Regression</div></div></div>""",
    unsafe_allow_html=True,
)
page = st.segmented_control(
    "Section",
    ["Check a URL", "Test results", "How it works"],
    default="Check a URL",
    selection_mode="single",
    label_visibility="collapsed",
)
if page in (None, "Check a URL"):
    st.subheader("Check a web address")
    st.write(
        "Paste a complete link. PhishGuard reads the text without opening the website."
    )
    choices = {
        "Prioritize detection": "high_recall",
        "Minimize cost": "min_cost",
        "Review uncertain links": "review",
    }
    mode = choices[st.radio("Decision rule", list(choices), horizontal=True)]
    explanations = {
        "high_recall": f"Alert at {pct(t['high_recall'])}/100 to prioritize catching phishing.",
        "min_cost": f"Alert at {pct(t['min_cost'])}/100. Validation counted a miss as ten false alarms. This mode can miss more phishing.",
        "review": f"Review scores from {pct(t['high_recall'])} up to {pct(t['low_false_alarms'])}. Alert at {pct(t['low_false_alarms'])} or above.",
    }
    st.caption(explanations[mode])
    with st.form("url", clear_on_submit=False):
        url = st.text_input(
            "Web address", placeholder="https://example.org/page", max_chars=4096
        )
        submitted = st.form_submit_button(
            "Analyze URL", type="primary", width="stretch"
        )
    if submitted:
        url = url.strip()
        if url and "://" not in url:
            url = "https://" + url
            st.caption("No scheme was given, so the address was scored with https://.")
        try:
            with st.spinner("Scoring the URL with Logistic Regression…"):
                r = predict_url(url, mode, bundle=lr_bundle)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
        else:
            known = is_known_official(url)
            if known:
                st.success(
                    "**Known official site** · The hostname is on PhishGuard's short built-in list. The forest score below is shown for reference and was not used for this verdict."
                )
            elif r["label"] == "Phishing alert":
                st.error(
                    "**Phishing alert** · This address reached the alert threshold. Check the source independently."
                )
            elif r["label"] == "Needs review":
                st.warning(
                    "**Needs review** · This result is unresolved. Check the source before continuing."
                )
            else:
                st.info(
                    "**Below alert threshold** · The model gave a low score. The destination remains unverified."
                )
            a, b = st.columns(2)
            a.metric("Logistic Regression score", f"{100 * r['score']:.2f} / 100")
            b.metric(
                "Alert threshold",
                pct(t["low_false_alarms" if mode == "review" else mode]) + " / 100",
            )
            with st.expander("What influenced the Logistic Regression score?"):
                for reason in r["reasons"]:
                    st.write("•", reason)
                st.caption(
                    "Contributions are computed in standardized-feature log-odds space. They describe model behavior; they do not prove causation."
                )
    st.caption(
        "Research demonstration. Ordinary pages can trigger alerts and phishing can receive low scores. Keep sensitive tokens and passwords out of the form."
    )
elif page == "Test results":
    st.subheader("Held-out results (original Random Forest study)")
    st.info("This results page reports the previously evaluated Random Forest submission. The active URL checker uses the separately validated Logistic Regression model; do not interpret these tables as Logistic Regression results.")
    names = {
        "Main comparison · DeepURLBench": "external",
        "Internal · PhiUSIIL": "it",
        "Additional sample · DeepURLBench": "blind",
        "Separate source · EdgePhish-5G": "other_source",
        "Fresh source · Yadav et al.": "fresh",
    }
    split = names[st.selectbox("Test set", list(names))]
    data = pd.read_csv(RES / "metrics.csv")
    rows = data[data.split == split].set_index("model")
    r = rows.loc["submission"]
    st.caption(
        f"{int(r.rows):,} URLs  ·  {int(r.TP + r.FN):,} phishing  ·  {int(r.TN + r.FP):,} legitimate"
    )
    a, b, c = st.columns(3)
    a.metric("Phishing recall", f"{r.recall:.2%}")
    b.metric("False alarm rate", f"{r.false_alarm_rate:.2%}")
    c.metric("Missed phishing", f"{int(r.FN):,}")
    st.caption("These figures use the default detection rule.")
    labels = {
        "original": "Original",
        "experimental": "Experimental",
        "submission": "Submission",
        "cost_minimum": "Submission, min. cost",
    }
    st.table(
        pd.DataFrame(
            [
                {
                    "Model": labels[k],
                    "Cutoff": pct(row.threshold),
                    "False alarms": f"{int(row.FP):,}",
                    "Misses": f"{int(row.FN):,}",
                    "F1": f"{row.f1:.2%}",
                }
                for k, row in rows.iterrows()
            ]
        ).set_index("Model")
    )
    st.write(
        {
            "it": "Legitimate links in this collection are bare homepages. This favors the original model.",
            "fresh": "These independent test URLs were reserved before scoring this release. Legitimate URLs in this source are bare homepages.",
            "other_source": "EdgePhish-5G was excluded from training. This split was used in earlier experiments.",
            "external": "The two DeepURLBench batches have different URLs and parent domains from training. They share a data source with the new model.",
            "blind": "This earlier holdout was also used to evaluate the experimental release. It shares a source with training.",
        }[split]
    )
    with st.expander("How many links needed review?"):
        z = pd.read_csv(RES / "review.csv").set_index("split").loc[split]
        st.write(
            f"{int(z.legitimate_review + z.phishing_review):,} URLs needed review, including {int(z.phishing_review):,} phishing links. These remain unresolved until checked."
        )
        st.table(
            pd.DataFrame(
                {
                    "True label": ["Phishing", "Legitimate"],
                    "Below cutoff": [int(z.phishing_low), int(z.legitimate_low)],
                    "Review": [int(z.phishing_review), int(z.legitimate_review)],
                    "Alert": [int(z.phishing_alert), int(z.legitimate_alert)],
                }
            ).set_index("True label")
        )
else:
    st.subheader("How Logistic Regression scores a link")
    st.markdown("""1. The app extracts **148 features** from the address, including hostname structure, path depth and patterns learned from training text.
2. A fitted StandardScaler standardizes those features using statistics learned from the training partition.
3. Logistic Regression combines the standardized features using learned coefficients and converts the result into a phishing probability. The app compares the unrounded score against the selected validation-derived cutoff. A score out of 100 is an uncalibrated model output.""")
    st.subheader("How training was checked")
    st.write(
        "The training pool contains 642,672 URLs. Separate groups taught the model text frequencies and decision rules. The four algorithms used the same five grouped folds on a training sample of 62,696 URLs."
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
        "The leaderboard uses each family’s best cross-validation setting. Validation cost and missed phishing determined the final forest and cutoff."
    )
    st.write(
        "The app performs no live site, certificate or reputation checks. A short built-in list of official hostnames overrides the verdict in the app; it is not part of the model or the reported results. A legitimate site can host a harmful page, and a suspicious-looking link can be harmless."
    )
