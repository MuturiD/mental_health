# Transformer-Based Model for Mental Health Categorization Using Social Media Data

Code and results for an MSc Data Science project at The Co-operative University of Kenya.
Four pre-trained transformers (BERT-base, RoBERTa-base, MentalBERT and DeBERTa-v3-base) were
fine-tuned under one shared protocol to sort Reddit posts into four mental-health topic
categories: Anxiety, Depression, Bipolar Disorder and Schizophrenia. The models were compared
with statistical tests and a documented multi-criteria decision matrix. The selected model,
MentalBERT, was then deployed as a local Streamlit proof of concept.

> **Not a diagnostic tool.** Labels come from the subreddit a post was published in. They
> describe the *topic* a text resembles, not the condition of the person who wrote it. The
> model must not be used for diagnosis, screening, triage or decisions about individuals.

## Main results

| | Macro F1 | Accuracy |
|---|---|---|
| MentalBERT, full held-out test set (53,234 posts) | 0.797 | 0.863 |
| Same model with temperature scaling and prior-shift correction (15,000-post test sample) | 0.842 | 0.886 |
| TF-IDF + logistic regression baseline (same test set) | 0.759 | 0.833 |

The results hold on test posts never used in benchmarking and on posts created after
MentalBERT's public release. Agreement depends heavily on words that name each community,
and the low precision on Schizophrenia comes from a class-prior shift that the correction
largely removes. Details are in `analysis/`.

## Repository layout

```
app.py                     Streamlit app (revised: calibrated, topic-framed, abstains when uncertain)
app_v1_as_submitted.py     The app as originally examined, kept for comparison
mh_classifier.py           Classifier used by the app: cleaning, calibration, prior correction, abstention
tests/                     Automated tests for the classifier and app safeguards (pytest)
configs/                   Project settings, model-selection record, calibration parameters
notebooks/
  01_systematic_review_and_benchmarking.ipynb   Benchmark of the four models (Colab, T4 GPU)
  02_train_and_export_best_model.ipynb          Production fine-tuning and export of MentalBERT
results/tables/            Benchmark scores, decision matrix, McNemar tests, final test report
results/figures/           Exploratory figures and diagrams
analysis/                  Supplementary analyses added after examination (see analysis/README.md)
model/                     Tokenizer and config of the fine-tuned checkpoint (weights not included)
Draw/                      Editable conceptual-framework diagram (draw.io)
```

## Data

The study uses the public Kaggle dataset
[*Mental Disorders Identification (Reddit)*](https://www.kaggle.com/datasets/kamaruladha/mental-disorders-identification-reddit-nlp)
(Kamaruladha, 2024), 701,787 posts. The data are **not redistributed** here. To reproduce the
splits, download the dataset, place it at `<data>/raw/mental_disorders_reddit.csv` and run
notebook 01, which writes `<data>/processed/{train,val,test}.csv` (seed 42). The CSV files in
`analysis/outputs/` list post identifiers only, so that the exact samples can be rebuilt; no
post text is stored in this repository.

## Model weights

The fine-tuned MentalBERT weights (`model/model.safetensors`, about 420 MB) are too large for
this repository. Recreate them with notebook 02, or contact the author. Place the file in
`model/` next to the tokenizer files that are already there.

## Running the app

```
pip install -r requirements.txt
streamlit run app.py
```

The app runs locally on a CPU. It does not store or log the text you enter, and Streamlit
usage statistics are switched off in `.streamlit/config.toml`.

## Tests

```
python -m pytest -q tests
```

## Citation

David Muturi Kamau (2026). *Transformer-based model for mental health categorization using
social media data* [MSc project, The Co-operative University of Kenya].
