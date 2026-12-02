"""
Streamlit deployment app -- Objective 4 (functional proof of concept, not a diagnostic tool).

Revised after examination (December 2026). The original version is kept as
app_v1_as_submitted.py. Prediction logic lives in mh_classifier.py so that the same code is
exercised by the test suite (tests/test_classifier.py) and the deployment evaluation
(docs/intent to sbmit/final corections/analysis/scripts/a06_deployment_eval.py).

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Privacy: the app has no logging, writes nothing to disk, and Streamlit usage statistics are
disabled in .streamlit/config.toml. Any hosting provider may still keep its own access logs
(IP address, time of request); the text itself is never stored by this app.
"""

import os

import pandas as pd
import streamlit as st

from mh_classifier import MAX_LEN, MODEL_DIR, Classifier

HERE = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_TABLE = os.path.join(HERE, "results", "tables", "02_benchmark_summary.csv")

st.set_page_config(page_title="Reddit Mental-Health Topic Classifier", page_icon="\U0001F4DD", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_classifier():
    if not os.path.isdir(MODEL_DIR) or not os.listdir(MODEL_DIR):
        return None
    return Classifier()


clf = load_classifier()

st.title("Reddit Mental-Health Topic Classifier")
st.caption("MSc Data Science research project, The Co-operative University of Kenya. Deployed model: MentalBERT (fine-tuned).")

st.warning(
    "**Research demonstration only. This is not a diagnostic or screening tool.** "
    "The model was trained on subreddit membership, so it can only say which of four Reddit communities "
    "a piece of text most resembles. It cannot tell whether anyone has a mental health condition, and it "
    "is often wrong. Do not use it to make decisions about any person. "
    "Text you enter is processed in memory only and is not stored or logged by this app. "
    "If you are in distress, please contact a qualified health professional or a crisis service.",
    icon="⚠️",
)

if clf is None:
    st.error(f"No model checkpoint found at `{MODEL_DIR}`. See README.md for how to place the checkpoint.")
    st.stop()

text_input = st.text_area(
    "Paste or write an English, Reddit-style post (at least 10 words):",
    height=180,
    placeholder="e.g. I haven't been able to sleep in days and my thoughts keep racing...",
)

if st.button("Classify", type="primary"):
    if not text_input.strip():
        st.info("Enter some text above first.")
    else:
        pred = clf.predict(text_input)
        if pred.status == "too_short":
            st.info("The text is too short to classify (the model was trained on posts of at least 10 words).")
        else:
            if pred.status == "uncertain":
                st.subheader("Result: uncertain")
                st.write(
                    f"The text does not clearly resemble any one of the four communities "
                    f"(highest calibrated probability {pred.probability:.0%}, below the {clf.threshold:.0%} threshold). "
                    "It may be about something else, or mix several topics."
                )
            else:
                st.subheader(f"Result: this text {pred.topic_label}")
                st.metric("Calibrated probability", f"{pred.probability:.0%}")
            if pred.truncated:
                st.caption(f"Only the first {MAX_LEN} of {pred.n_tokens} tokens were read by the model.")
            st.bar_chart(pd.Series(pred.probabilities, name="Calibrated probability"))
            st.caption(
                "Probabilities are calibrated on held-out validation data and adjusted to the class balance of the "
                "Reddit data. They describe agreement with subreddit labels, not the likelihood of any diagnosis."
            )

with st.expander("How was this model selected? (Objectives 1-3 summary)"):
    st.write(
        "Four transformer models were fine-tuned under one protocol and compared with significance tests. "
        "RoBERTa-base and DeBERTa-v3-base had the highest Macro F1; MentalBERT was selected by a weighted decision "
        "matrix that gives weight to domain-specific pre-training. The choice holds only while that criterion carries "
        "at least about 16% of the weight; see Chapter Four of the project report."
    )
    if os.path.exists(BENCHMARK_TABLE):
        st.dataframe(pd.read_csv(BENCHMARK_TABLE), use_container_width=True)
