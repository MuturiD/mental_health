"""
a05_calibration_thresholds.py - examiner corrections 9, 10, 11, 12 and the validity checks.

Uses the logits saved by a02 (deployed MentalBERT checkpoint, CPU re-scoring) to:
  * confirm the re-scored test sample reproduces Table 4.8,
  * report results on test posts never touched by the 20,001-post benchmark sample,
  * report results on posts created after MentalBERT's public release (cannot be in its pre-training corpus),
  * compare posts with and without explicit label cue words,
  * measure calibration (ECE) and fit temperature scaling on validation only,
  * evaluate prior-shift correction (Saerens et al., 2002) and validation-tuned class biases
    as alternatives to the default argmax rule for the Schizophrenia precision/recall trade-off,
  * build selective-prediction (abstain) curves and export calibration settings for the app.
Usage: py a05_calibration_thresholds.py <data_dir> <outputs_dir> <configs_dir>
"""
import sys, re, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support, confusion_matrix

DATA, OUT, CFG = sys.argv[1:4]
CATS = ['Anxiety', 'Bipolar Disorder', 'Depression', 'Schizophrenia']
LABEL_INDEX = {c: i for i, c in enumerate(CATS)}
rng = np.random.default_rng(42)
res = {}

# training-split (population) priors and the effective prior the production model was trained under
POP = np.array([115812, 28243, 93513, 10855], float); POP /= POP.sum()
prod_counts = np.array([15000, 15000, 15000, 10855], float)
w = prod_counts.sum() / (4 * prod_counts)
EFF = prod_counts * w; EFF /= EFF.sum()            # = 0.25 each: 'balanced' weights equalise the classes
res['priors'] = {'population_train_split': dict(zip(CATS, POP.round(4))), 'effective_training': dict(zip(CATS, EFF.round(4)))}


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def metrics(y, p):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=range(4), zero_division=0)
    return {'n': int(len(y)), 'macro_f1': round(f1_score(y, p, average='macro'), 4), 'accuracy': round(accuracy_score(y, p), 4),
            'per_class': {CATS[i]: {'P': round(pr[i], 4), 'R': round(rc[i], 4), 'F1': round(f1[i], 4), 'support': int(sup[i])} for i in range(4)}}


def boot_ci(y, p, B=1000):
    n = len(y); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n); vals.append(f1_score(y[i], p[i], average='macro'))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def ece(probs, y, bins=15):
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == y)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return round(float(e), 4)


def nll(probs, y):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


Lv = np.load(f'{OUT}/logits_val.npy'); Lt = np.load(f'{OUT}/logits_test.npy')
mv = pd.read_csv(f'{OUT}/meta_val.csv'); mt = pd.read_csv(f'{OUT}/meta_test.csv')
yv, yt = mv['label'].values, mt['label'].values

# ---------------------------------------------------------------- 1. default rule, reproduction check
pt = Lt.argmax(1)
res['test_sample_default'] = metrics(yt, pt)
res['test_sample_default']['macro_f1_95ci'] = boot_ci(yt, pt)
res['test_sample_default']['confusion'] = confusion_matrix(yt, pt, labels=range(4)).tolist()
res['val_sample_default'] = metrics(yv, Lv.argmax(1))

# ---------------------------------------------------------------- 2. subsets of the test sample
te_full = pd.read_csv(f'{DATA}/processed/test.csv', usecols=['post_id', 'full_text'])
mt = mt.merge(te_full, on='post_id', how='left'); mt['full_text'] = mt['full_text'].fillna('')
assert (mt['label'].values == yt).all()

# benchmark sample rebuilt exactly as in notebook 01 (see a01_data_audit.py)
def clean_text(text):
    if not isinstance(text, str): return ''
    text = re.sub(r'http\S+|www\.\S+', '', text); text = re.sub(r'&amp;|&lt;|&gt;|&quot;', ' ', text)
    text = re.sub(r'\[deleted\]|\[removed\]', '', text, flags=re.IGNORECASE); text = re.sub(r'[^\w\s\'\-\.]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip().lower()
CMAP = {'depression': 'Depression', 'Anxiety': 'Anxiety', 'bipolar': 'Bipolar Disorder', 'schizophrenia': 'Schizophrenia'}
raw = pd.read_csv(f'{DATA}/raw/mental_disorders_reddit.csv', usecols=['title', 'selftext', 'subreddit'])
raw['category'] = raw['subreddit'].map(CMAP); raw = raw[raw['category'].notna()]
raw['full_text'] = (raw['title'].fillna('') + ' ' + raw['selftext'].fillna('')).apply(clean_text)
raw = raw[raw['full_text'].str.split().str.len() >= 10].drop_duplicates('full_text').reset_index(drop=True)
bench = pd.concat([g.sample(n=min(len(g), max(200, round(20000 * len(g) / len(raw)))), random_state=42)
                   for _, g in raw.groupby('category')])
bset = set(bench['full_text']); del raw
touched = mt['full_text'].isin(bset).values
res['test_sample_untouched_by_benchmark'] = metrics(yt[~touched], pt[~touched])
res['test_sample_untouched_by_benchmark']['n_touched_excluded'] = int(touched.sum())

ts = pd.to_datetime(mt['created_utc'], unit='s', utc=True)
post = (ts >= pd.Timestamp('2021-11-01', tz='UTC')).values  # MentalBERT released on arXiv 29 Oct 2021
res['test_sample_after_mentalbert_release'] = metrics(yt[post], pt[post])
res['test_sample_before_mentalbert_release'] = metrics(yt[~post], pt[~post])
y22 = (ts >= pd.Timestamp('2022-07-01', tz='UTC')).values
res['test_sample_from_2022_07'] = metrics(yt[y22], pt[y22])

CUE = re.compile(r'\banxi\w*|\bdepress\w*|\bbipolar\b|\bmania\b|\bmanic\b|\bhypomani\w*|\bschizo\w*|\bpsychos[ie]s\b|\bpsychotic\b')
cue = mt['full_text'].str.contains(CUE).values
res['test_sample_with_cue_words'] = metrics(yt[cue], pt[cue])
res['test_sample_without_cue_words'] = metrics(yt[~cue], pt[~cue])
# own-label cue: post contains the cue word of its own class
own = {0: r'\banxi\w*', 1: r'\bbipolar\b|\bmania\b|\bmanic\b|\bhypomani\w*', 2: r'\bdepress\w*', 3: r'\bschizo\w*|\bpsychos[ie]s\b|\bpsychotic\b'}
own_m = np.array([bool(re.search(own[l], t)) for l, t in zip(yt, mt['full_text'])])
res['test_sample_own_label_cue_present'] = metrics(yt[own_m], pt[own_m])
res['test_sample_own_label_cue_absent'] = metrics(yt[~own_m], pt[~own_m])
# Schizophrenia false positives: how often do they contain a psychosis cue?
sch_rx = re.compile(own[3])
fp = (pt == 3) & (yt != 3); tn = (pt != 3) & (yt != 3)
res['schizophrenia_fp_cue_rate'] = {'n_fp': int(fp.sum()),
    'pct_fp_with_psychosis_cue': round(float(mt['full_text'][fp].str.contains(sch_rx).mean() * 100), 1),
    'pct_non_sch_tn_with_psychosis_cue': round(float(mt['full_text'][tn].str.contains(sch_rx).mean() * 100), 1),
    'fp_true_class_counts': {CATS[k]: int(((pt == 3) & (yt == k)).sum()) for k in range(3)}}

# ---------------------------------------------------------------- 3. calibration (fit on validation only)
Ts = np.round(np.arange(0.5, 5.01, 0.01), 2)
T = float(Ts[np.argmin([nll(softmax(Lv / t), yv) for t in Ts])])
res['temperature'] = T
P_raw_t, P_raw_v = softmax(Lt), softmax(Lv)
P_T_t, P_T_v = softmax(Lt / T), softmax(Lv / T)
ratio = POP / EFF
def prior_adj(P):
    Q = P * ratio; return Q / Q.sum(1, keepdims=True)
P_TP_t, P_TP_v = prior_adj(P_T_t), prior_adj(P_T_v)
P_P_t = prior_adj(P_raw_t)

# per-class log-bias tuned on validation to maximise Macro F1 (coordinate search)
b = np.zeros(4); grid = np.round(np.arange(-3, 3.01, 0.05), 2)
logv = np.log(np.clip(P_T_v, 1e-12, 1))
for _ in range(4):
    for k in range(4):
        best = (-1, 0)
        for g in grid:
            bb = b.copy(); bb[k] = g
            s = f1_score(yv, (logv + bb).argmax(1), average='macro')
            if s > best[0]: best = (s, g)
        b[k] = best[1]
b -= b[0]
logt = np.log(np.clip(P_T_t, 1e-12, 1))
res['val_tuned_log_bias'] = dict(zip(CATS, b.round(2)))

rules = {
    'R0 default argmax (as deployed)': (P_raw_t, P_raw_v),
    'R1 temperature scaling only': (P_T_t, P_T_v),
    'R2 prior-shift correction (raw)': (P_P_t, prior_adj(P_raw_v)),
    'R3 temperature + prior-shift correction': (P_TP_t, P_TP_v),
    'R4 temperature + validation-tuned class biases': (softmax(logt + b), softmax(logv + b)),
}
res['rules'] = {}
for name, (Pt_, Pv_) in rules.items():
    m = metrics(yt, Pt_.argmax(1))
    m['ece_test'] = ece(Pt_, yt); m['ece_val'] = ece(Pv_, yv); m['nll_test'] = round(nll(Pt_, yt), 4)
    m['macro_f1_95ci'] = boot_ci(yt, Pt_.argmax(1), B=500)
    m['val_macro_f1'] = round(f1_score(yv, Pv_.argmax(1), average='macro'), 4)
    m['confusion'] = confusion_matrix(yt, Pt_.argmax(1), labels=range(4)).tolist()
    res['rules'][name] = m

# ---------------------------------------------------------------- 4. selective prediction (abstain) on R3 probabilities
sel = []
for thr in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
    for split, P, y in (('val', P_TP_v, yv), ('test', P_TP_t, yt)):
        keep = P.max(1) >= thr
        sel.append({'threshold': thr, 'split': split, 'coverage': round(float(keep.mean()), 4),
                    'accuracy_covered': round(accuracy_score(y[keep], P[keep].argmax(1)), 4),
                    'macro_f1_covered': round(f1_score(y[keep], P[keep].argmax(1), average='macro'), 4)})
res['selective_prediction_R3'] = sel
# validation-chosen threshold: smallest threshold giving >= 90% accuracy on covered validation posts
cand = [s for s in sel if s['split'] == 'val' and s['accuracy_covered'] >= 0.90]
thr_star = min(c['threshold'] for c in cand) if cand else 0.6
res['abstain_threshold_chosen_on_val'] = thr_star

json.dump(res, open(f'{OUT}/a05_calibration_thresholds.json', 'w'), indent=2, default=float)
json.dump({'temperature': T, 'log_prior_ratio': dict(zip(CATS, np.log(ratio).round(4))),
           'abstain_threshold': thr_star, 'categories': CATS,
           'source': 'analysis/scripts/a05_calibration_thresholds.py - fitted on a 6,000-post random validation sample'},
          open(f'{CFG}/calibration.json', 'w'), indent=2)
print(json.dumps({k: res[k] for k in ['temperature', 'val_tuned_log_bias', 'abstain_threshold_chosen_on_val']}, indent=1))
for k, v in res['rules'].items():
    print(k, v['macro_f1'], v['accuracy'], v['per_class']['Schizophrenia'], 'ECE', v['ece_test'])
for k in ['test_sample_default', 'test_sample_untouched_by_benchmark', 'test_sample_after_mentalbert_release',
          'test_sample_before_mentalbert_release', 'test_sample_with_cue_words', 'test_sample_without_cue_words',
          'test_sample_own_label_cue_present', 'test_sample_own_label_cue_absent']:
    print(k, res[k]['n'], res[k]['macro_f1'], res[k]['accuracy'])
print(res['schizophrenia_fp_cue_rate'])
