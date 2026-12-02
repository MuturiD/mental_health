"""
mh_classifier.py - prediction logic shared by the Streamlit app (app.py), the test suite
(tests/test_classifier.py) and the deployment evaluation (analysis/scripts/a06_deployment_eval.py).

Changes made in response to the examiners' corrections:
  * probabilities are calibrated (temperature scaling) and adjusted from the near-balanced
    training prior back to the population prior (Saerens et al., 2002), using settings fitted
    on validation data only (configs/calibration.json);
  * an "uncertain" outcome is returned instead of forcing one of the four labels when the
    calibrated top probability is below the validation-chosen threshold, or when the input
    is too short to classify;
  * labels are framed as topics ("resembles r/Anxiety discussions"), never as conditions;
  * nothing is written to disk or logged: the text exists only in memory during the call.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(HERE, "model"))
CALIBRATION_PATH = os.path.join(HERE, "configs", "calibration.json")
SELECTION_PATH = os.path.join(HERE, "configs", "model_selection.json")
MAX_LEN = 256
MIN_WORDS = 10  # same minimum length as the training data cleaning step

TOPIC_LABEL = {
    "Anxiety": "resembles posts in r/Anxiety",
    "Bipolar Disorder": "resembles posts in r/bipolar",
    "Depression": "resembles posts in r/depression",
    "Schizophrenia": "resembles posts in r/schizophrenia",
}


def clean_text(text: str) -> str:
    """Identical to the cleaning used for the training data (notebook 01, Section 3.8)."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"&amp;|&lt;|&gt;|&quot;|&#\d+;", " ", text)
    text = re.sub(r"\[deleted\]|\[removed\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[^\w\s'\-\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


@dataclass
class Prediction:
    status: str                 # "ok" | "uncertain" | "too_short"
    category: str | None        # one of the four categories, or None
    topic_label: str | None     # topic framing shown to the user
    probability: float | None   # calibrated, prior-adjusted top probability
    probabilities: dict | None  # calibrated, prior-adjusted probability per category
    raw_softmax: dict | None    # uncalibrated softmax (as in the originally deployed app)
    n_tokens: int = 0
    truncated: bool = False


class Classifier:
    def __init__(self, model_dir: str = MODEL_DIR, calibration_path: str = CALIBRATION_PATH):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        with open(SELECTION_PATH) as f:
            self.categories = json.load(f)["categories"]
        with open(calibration_path) as f:
            cal = json.load(f)
        assert cal["categories"] == self.categories, "calibration and label order disagree"
        self.temperature = float(cal["temperature"])
        self.log_prior_ratio = np.array([cal["log_prior_ratio"][c] for c in self.categories])
        self.threshold = float(cal["abstain_threshold"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

    def predict(self, text: str) -> Prediction:
        cleaned = clean_text(text)
        if len(cleaned.split()) < MIN_WORDS:
            return Prediction("too_short", None, None, None, None, None)
        enc = self.tokenizer(cleaned, truncation=True, max_length=MAX_LEN, return_tensors="pt",
                             return_overflowing_tokens=False)
        n_full = len(self.tokenizer(cleaned, truncation=False)["input_ids"])
        with self.torch.inference_mode():
            logits = self.model(**enc).logits.squeeze(0).numpy().astype(float)
        raw = np.exp(logits - logits.max()); raw /= raw.sum()
        z = logits / self.temperature + self.log_prior_ratio
        p = np.exp(z - z.max()); p /= p.sum()
        k = int(p.argmax())
        status = "ok" if p[k] >= self.threshold else "uncertain"
        cat = self.categories[k]
        return Prediction(
            status=status,
            category=cat if status == "ok" else None,
            topic_label=TOPIC_LABEL[cat] if status == "ok" else None,
            probability=float(p[k]),
            probabilities=dict(zip(self.categories, map(float, p))),
            raw_softmax=dict(zip(self.categories, map(float, raw))),
            n_tokens=n_full,
            truncated=n_full > MAX_LEN,
        )
