# Supplementary analyses

These scripts produced every number added to the project after examination. They read the
original data splits and the deployed MentalBERT checkpoint; **no model was retrained**. All
random sampling uses seed 42.

| Script | What it does | Output (in `outputs/`) |
|---|---|---|
| `a01_data_audit.py` | Cleaning and removal accounting, split manifest, benchmark-to-test overlap, near-duplicate checks, category-word rates, token-truncation rates | `a01_data_audit.json`, `manifest_*.csv` |
| `a02_mentalbert_inference.py` | CPU re-scoring of the deployed MentalBERT on 6,000 validation and 15,000 test posts | `logits_*.npy`, `meta_*.csv`, `a02_inference_meta.json` |
| `a03_stats_and_sensitivity.py` | Exact McNemar tests with Holm correction, accuracy CIs, revised decision matrix, rank-reversal thresholds, Monte Carlo weight analysis | `a03_*.json/csv` |
| `a04_baselines.py` | Majority and TF-IDF + logistic-regression baselines on the production protocol; weighting and cue-masking ablations; 5 repeated samples; temporal check | `a04_baselines.json` |
| `a04b_benchmark_baselines.py` | The same baselines on the exact 20,001-post benchmark protocol | `a04b_benchmark_baselines.json` |
| `a05_calibration_thresholds.py` | Untouched, post-release and cue-word subsets; ECE; temperature scaling; prior-shift correction; tuned biases; abstention thresholds | `a05_calibration_thresholds.json`, `../configs/calibration.json` |
| `a06_deployment_eval.py` | 23-input deployment battery comparing the original and revised app; cold and warm latency | `a06_deployment_eval.json` |
| `a07_conceptual_framework.py` | Redraws the conceptual framework figure | `figure_2_1_conceptual_framework_revised.png` |

`outputs/` holds post identifiers, labels, timestamps and model logits only. No post text is
stored in this repository.

## Running

Run from the repository root. `D` is a folder containing `processed/train.csv`,
`processed/val.csv`, `processed/test.csv` and `raw/mental_disorders_reddit.csv` (see the main
README for how these are produced from the Kaggle dataset). Scripts `a01`, `a02` and `a06`
need the fine-tuned checkpoint in `model/`.

```
py analysis/scripts/a01_data_audit.py D analysis/outputs model/tokenizer.json
py analysis/scripts/a02_mentalbert_inference.py D model analysis/outputs     # about 2 h on a laptop CPU
py analysis/scripts/a03_stats_and_sensitivity.py results/tables analysis/outputs
py analysis/scripts/a04_baselines.py D analysis/outputs
py analysis/scripts/a04b_benchmark_baselines.py D analysis/outputs
py analysis/scripts/a05_calibration_thresholds.py D analysis/outputs configs
py analysis/scripts/a06_deployment_eval.py . analysis/outputs
py analysis/scripts/a07_conceptual_framework.py analysis/outputs
```

On Windows, set `PYTHONIOENCODING=utf-8` first if the console cannot print some characters.
