"""
Streamlit deployment app -- Objective 4.

Loads the fine-tuned model checkpoint produced by
notebooks/02_train_and_export_best_model.ipynb and classifies a single
user-submitted post into one of the four mental health categories.

Run locally with:
    streamlit run app.py

Before running: unzip the checkpoint downloaded from Drive
(<BEST_MODEL>_deployed_model.zip) into a folder named "model" next to this
file, so the layout looks like:

    chapter 4 and 5 models rn/
    |-- app.py
    |-- model/
    |   |-- config.json
    |   |-- model.safetensors  (or pytorch_model.bin)
    |   |-- tokenizer.json / vocab.txt / ...
    `-- ...
"""

import json
import os

import pandas as pd
import streamlit as st
import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "model"))
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "configs", "config.yaml")
SELECTION_PATH = os.path.join(os.path.dirname(__file__), "configs", "model_selection.json")
BENCHMARK_TABLE = os.path.join(os.path.dirname(__file__), "results", "tables", "02_benchmark_summary.csv")

st.set_page_config(page_title="Mental Health Post Classifier", page_icon="\U0001F9E0", layout="centered")


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    with open(SELECTION_PATH) as f:
        selection = json.load(f)
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    if not os.path.isdir(MODEL_DIR) or not os.listdir(MODEL_DIR):
        return None, None, selection, cfg

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    return model, tokenizer, selection, cfg


def clean_text(text: str) -> str:
    import re

    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"&amp;|&lt;|&gt;|&quot;|&#\d+;", " ", text)
    text = re.sub(r"\[deleted\]|\[removed\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[^\w\s'\-\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


model, tokenizer, selection, cfg = load_model()

st.title("Mental Health Post Classifier")
st.caption(
    f"MSc Research Project — {cfg['project']['institution'] if cfg else 'Cooperative University of Kenya'} · "
    f"Deployed model: **{selection['selected_model'] if selection else 'N/A'}**"
)

st.warning(
    "**This is an academic research demonstration, not a diagnostic tool.** "
    "Its predictions are not a clinical or medical assessment. No text you enter below is "
    "stored, logged, or shared — it is processed only in memory to produce a prediction. "
    "If you are experiencing distress, please contact a qualified mental health professional "
    "or a crisis service in your area.",
    icon="⚠️",
)

if model is None:
    st.error(
        f"No model checkpoint found at `{MODEL_DIR}`. Run "
        "`notebooks/02_train_and_export_best_model.ipynb` on Colab, download the resulting "
        "zip, and unzip it into a `model/` folder next to `app.py`."
    )
    st.stop()

CATEGORIES = selection["categories"]
CONF_THRESH = cfg["training"]["confidence_threshold"]

text_input = st.text_area(
    "Paste or write a Reddit-style post:",
    height=180,
    placeholder="e.g. I haven't been able to sleep in days and my thoughts keep racing...",
)

if st.button("Classify", type="primary"):
    if not text_input.strip():
        st.info("Enter some text above first.")
    else:
        cleaned = clean_text(text_input)
        inputs = tokenizer(cleaned, truncation=True, max_length=cfg["training"]["max_seq_length"], return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).squeeze().numpy()

        pred_idx = probs.argmax()
        pred_category = CATEGORIES[pred_idx]
        confidence = float(probs[pred_idx])

        st.subheader(f"Predicted category: {pred_category}")
        st.metric("Confidence", f"{confidence:.1%}")
        if confidence < CONF_THRESH:
            st.caption(
                f"Note: confidence is below the {CONF_THRESH:.0%} threshold used in this study "
                "to flag high-confidence predictions — treat this result as uncertain."
            )

        st.bar_chart(pd.Series(probs, index=CATEGORIES, name="Probability"))

with st.expander("How was this model selected? (Objectives 1–3 summary)"):
    st.write(
        "Four transformer architectures were fine-tuned and benchmarked under identical "
        "conditions; the table below shows the empirical comparison. The final model was "
        "selected via a weighted decision matrix combining empirical performance, domain "
        "pre-training relevance, computational efficiency and literature evidence "
        "(see `configs/model_selection.json` and `results/tables/02_decision_matrix.csv`)."
    )
    if os.path.exists(BENCHMARK_TABLE):
        bench_df = pd.read_csv(BENCHMARK_TABLE)
        st.dataframe(bench_df, use_container_width=True)
    st.caption(f"Selected model: **{selection['selected_model']}** — see `configs/model_selection.json` for full rationale.")
