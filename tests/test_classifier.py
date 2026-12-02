"""
Test suite for the deployed classifier (examiner correction 12).

Run from the project folder:   py -m pytest -q tests
The model-dependent tests are skipped automatically if the checkpoint is not present.
"""
import ast
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from mh_classifier import MODEL_DIR, TOPIC_LABEL, clean_text  # noqa: E402

HAS_MODEL = os.path.isdir(MODEL_DIR) and any(f.endswith(".safetensors") for f in os.listdir(MODEL_DIR))


# ---------------------------------------------------------------- cleaning (no model needed)
def test_clean_text_matches_training_rules():
    assert clean_text("Check https://x.com &amp; [removed] NOW!!") == "check now"
    assert clean_text(None) == ""
    assert clean_text("   ") == ""


def test_app_and_classifier_have_no_logging_or_file_writes():
    """Static check: no logging calls and no file writes anywhere in the serving code."""
    for name in ("app.py", "mh_classifier.py"):
        tree = ast.parse(open(os.path.join(ROOT, name), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom):
                mods = [a.name for a in node.names] + ([node.module] if getattr(node, "module", None) else [])
                assert not any(m and m.split(".")[0] in ("logging", "sqlite3", "csv", "pickle") for m in mods), name
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "open":
                mode = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else "r"
                assert "w" not in mode and "a" not in mode, f"{name} opens a file for writing"


def test_telemetry_disabled():
    cfg = open(os.path.join(ROOT, ".streamlit", "config.toml"), encoding="utf-8").read()
    assert "gatherUsageStats = false" in cfg


# ---------------------------------------------------------------- model behaviour
@pytest.fixture(scope="module")
def clf():
    if not HAS_MODEL:
        pytest.skip("model checkpoint not present")
    from mh_classifier import Classifier
    return Classifier()


def test_blank_and_short_inputs_are_not_classified(clf):
    for t in ("", "   ", "help", "I feel bad today"):
        assert clf.predict(t).status == "too_short"


def test_probabilities_are_valid(clf):
    p = clf.predict("I have been feeling on edge every day this month and my chest gets tight whenever I think about work.")
    assert p.status in ("ok", "uncertain")
    assert abs(sum(p.probabilities.values()) - 1) < 1e-6
    assert set(p.probabilities) == set(TOPIC_LABEL)


def test_long_input_is_truncated_not_rejected(clf):
    p = clf.predict("I keep worrying about everything and I cannot relax at all. " * 120)
    assert p.truncated and p.status in ("ok", "uncertain")


def test_prediction_writes_no_files(clf, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = set(os.listdir(tmp_path))
    clf.predict("My mood has been swinging between very high energy and crashing for weeks and I am tired of it.")
    assert set(os.listdir(tmp_path)) == before


def test_output_uses_topic_framing(clf):
    p = clf.predict("Every morning I wake up with a racing heart and dread about what could go wrong during the day.")
    if p.status == "ok":
        assert p.topic_label.startswith("resembles posts in r/")
