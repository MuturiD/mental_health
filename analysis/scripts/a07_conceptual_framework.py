"""a07_conceptual_framework.py - redrawn Figure 2.1 (examiner: framework figure not clear)."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = sys.argv[1]
plt.rcParams["font.family"] = "Times New Roman"
fig, ax = plt.subplots(figsize=(6.6, 5.0), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 76); ax.axis("off")
INK, ACC, FILL, FILL2 = "#1f1f1f", "#1f4e79", "#eef3f8", "#f7f7f7"


def box(x, y, w, h, title, body, fill=FILL, dashed=False, tsize=7.2, bsize=6.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", lw=0.9,
                                ec=ACC if not dashed else "#7f7f7f", fc=fill, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=bsize, color=INK, linespacing=1.25)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=ACC))


# column headings
for x, t in ((12, "INDEPENDENT VARIABLE"), (37.5, "CONTROLLED CONDITIONS"), (63, "DEPENDENT VARIABLES"), (88, "SELECTION AND OUTCOME")):
    ax.text(x, 74.5, t, ha="center", va="center", fontsize=6.6, fontweight="bold", color=ACC)

box(1, 46, 22, 24, "Pre-trained checkpoint",
    "BERT-base\nRoBERTa-base\nDeBERTa-v3-base\nMentalBERT\n(domain-adapted on\nmental-health Reddit text)\n\nArchitecture and pre-training\ncorpus vary together")
box(1, 19, 22, 21, "Data-generating process",
    "User writes a post and\nchooses a subreddit\n\nLabel = subreddit\n(proxy topic label,\nnot a diagnosis)", fill=FILL2)
box(26.5, 46, 22, 24, "Fine-tuning protocol",
    "Same data splits (seed 42)\nSame hyperparameters\nSame class-weighting rule\nSame 256-token limit\n\nHeld constant; not\ncompared as a factor")
box(52, 46, 22, 24, "Performance metrics",
    "Macro F1 (primary)\nAccuracy, per-class\nprecision and recall\nCalibration (ECE)\n\nUncertainty: McNemar\n(Holm-adjusted), bootstrap")
box(77, 46, 22, 24, "Model selection",
    "Weighted decision matrix\n(5 criteria, documented\nanchors) + sensitivity\nand rank-reversal analysis")
box(77, 22, 22, 16, "Selected model",
    "Evaluated once on the\nheld-out test set and\nthe untouched subset")
box(77, 3, 22, 16, "Proof-of-concept app",
    "Topic-framed output\nCalibrated probabilities\nAbstain when uncertain\nNo storage or logging")

arrow(23.4, 58, 26.1, 58); arrow(48.9, 58, 51.6, 58); arrow(74.4, 58, 76.6, 58)
arrow(88, 45.4, 88, 38.6); arrow(88, 21.4, 88, 19.6)
arrow(12, 40.6, 12, 45.4)
ax.text(12, 39.0, "", fontsize=5)

# evaluation / selection boundary
ax.add_patch(FancyBboxPatch((50.6, 44.4), 49.7, 27.0, boxstyle="round,pad=0.2,rounding_size=1.2", lw=0.8, ec="#7f7f7f", fc="none", ls=(0, (4, 3))))
ax.text(63, 43.2, "Selection boundary: benchmark and\nvalidation evidence only", ha="center", va="top", fontsize=5.6, style="italic", color="#555555")

# validity threats band
box(26.5, 13, 47.5, 21, "Validity threats examined",
    "Label validity: community language and explicit cue words\n"
    "Leakage: exact and near-duplicate posts across splits;\n"
    "benchmark posts inside the final test set\n"
    "Pre-training overlap: posts created after MentalBERT's release\n"
    "Prior shift: near-balanced training sample vs. imbalanced test data\n"
    "No author identifiers: user-level leakage cannot be excluded",
    fill="#fbf3e6", dashed=True, bsize=6.0)
arrow(62, 34.6, 62, 40.0)

plt.savefig(OUT, bbox_inches="tight", facecolor="white")
print("saved", OUT)
