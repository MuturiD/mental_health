"""
a04_baselines.py - examiner chapter-3 request for a majority and a TF-IDF/linear baseline,
repeated seeds, a weighting ablation and an explicit-label-cue ablation (CPU only).

Protocols mirror the transformer runs:
  B  = benchmark protocol: the 20,001-post sample, train 14,000 / test 3,001 (seed 42)
  P  = production protocol: the 55,855-post capped training sample -> full 53,234 test set
Usage: py a04_baselines.py <data_dir> <out_dir>
"""
import sys, re, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, precision_recall_fscore_support

DATA, OUT = sys.argv[1:3]
LABEL_INDEX = {'Anxiety': 0, 'Bipolar Disorder': 1, 'Depression': 2, 'Schizophrenia': 3}
CATS = list(LABEL_INDEX)
CUE_RX = re.compile(r'\banxi\w*|\bdepress\w*|\bbipolar\b|\bmania\b|\bmanic\b|\bhypomani\w*|'
                    r'\bschizo\w*|\bpsychos[ie]s\b|\bpsychotic\b')
t0 = time.time()
res = {}


def mask(s):
    return CUE_RX.sub(' ', s)


def fit_eval(tr_text, tr_y, te_text, te_y, balanced=True, seed=42):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
    Xtr = vec.fit_transform(tr_text); Xte = vec.transform(te_text)
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight='balanced' if balanced else None, random_state=seed)
    clf.fit(Xtr, tr_y)
    p = clf.predict(Xte)
    pr, rc, f1, _ = precision_recall_fscore_support(te_y, p, labels=range(4), zero_division=0)
    return {'macro_f1': round(f1_score(te_y, p, average='macro'), 4), 'accuracy': round(accuracy_score(te_y, p), 4),
            'per_class': {CATS[i]: {'P': round(pr[i], 3), 'R': round(rc[i], 3), 'F1': round(f1[i], 3)} for i in range(4)}}, p


def majority(te_y, tr_y):
    maj = np.bincount(tr_y).argmax(); p = np.full_like(te_y, maj)
    return {'macro_f1': round(f1_score(te_y, p, average='macro'), 4), 'accuracy': round(accuracy_score(te_y, p), 4),
            'predicts': CATS[maj]}


cols = ['full_text', 'category', 'created_utc']
tr = pd.read_csv(f'{DATA}/processed/train.csv', usecols=cols)
te = pd.read_csv(f'{DATA}/processed/test.csv', usecols=cols)
for d in (tr, te):
    d['full_text'] = d['full_text'].fillna(''); d['y'] = d['category'].map(LABEL_INDEX)

# production sample, exactly as notebook 02 (seed 42), plus four further seeds
def prod_sample(seed):
    return pd.concat([g.sample(min(len(g), 15000), random_state=seed) for _, g in tr.groupby('y')])

P = prod_sample(42)
res['P_majority'] = majority(te['y'].values, P['y'].values)
res['P_majority_population_prior'] = majority(te['y'].values, tr['y'].values)
r, p_main = fit_eval(P['full_text'], P['y'], te['full_text'], te['y'].values, balanced=True)
res['P_tfidf_lr_balanced'] = r; print('P balanced', r['macro_f1'], round(time.time() - t0), flush=True)
r, _ = fit_eval(P['full_text'], P['y'], te['full_text'], te['y'].values, balanced=False)
res['P_tfidf_lr_unweighted'] = r; print('P unweighted', r['macro_f1'], flush=True)
r, _ = fit_eval(P['full_text'].map(mask), P['y'], te['full_text'].map(mask), te['y'].values, balanced=True)
res['P_tfidf_lr_balanced_cues_masked'] = r; print('P masked', r['macro_f1'], flush=True)

# repeated seeds (different training draws + solver seed)
seeds = []
for s in (1, 2, 3, 4, 5):
    Ps = prod_sample(s)
    r, _ = fit_eval(Ps['full_text'], Ps['y'], te['full_text'], te['y'].values, balanced=True, seed=s)
    seeds.append(r['macro_f1']); print('seed', s, r['macro_f1'], flush=True)
res['P_tfidf_lr_balanced_5_seeds'] = {'macro_f1': seeds, 'mean': round(float(np.mean(seeds)), 4), 'sd': round(float(np.std(seeds, ddof=1)), 4)}

# temporal check: train only on posts before 2022-01-01, test on test-set posts from 2022-07-01 on
cut_tr, cut_te = pd.Timestamp('2022-01-01', tz='UTC').timestamp(), pd.Timestamp('2022-07-01', tz='UTC').timestamp()
early = tr[tr['created_utc'] < cut_tr]
Pe = pd.concat([g.sample(min(len(g), 15000), random_state=42) for _, g in early.groupby('y')])
late = te[te['created_utc'] >= cut_te]
r, _ = fit_eval(Pe['full_text'], Pe['y'], late['full_text'], late['y'].values, balanced=True)
res['temporal_tfidf_train_pre2022_test_from_2022_07'] = dict(r, n_train=len(Pe), n_test=len(late),
                                                            train_by_class=Pe['category'].value_counts().to_dict())
# same test window, contemporaneous training (random production sample) for comparison
lm = te['created_utc'] >= cut_te
res['P_tfidf_lr_balanced_on_test_from_2022_07'] = {'macro_f1': round(f1_score(te['y'][lm], p_main[lm.values], average='macro'), 4),
                                                   'accuracy': round(accuracy_score(te['y'][lm], p_main[lm.values]), 4)}
print('temporal', res['temporal_tfidf_train_pre2022_test_from_2022_07']['macro_f1'], flush=True)

# ---------------------------------------------------------------- benchmark protocol
raw_cols = ['full_text', 'category']
allc = pd.concat([tr[raw_cols], pd.read_csv(f'{DATA}/processed/val.csv', usecols=raw_cols), te[raw_cols]])
allc['full_text'] = allc['full_text'].fillna('')
# order-independent reconstruction is not possible from the split files, so the benchmark
# baseline uses a fresh stratified 20,001 sample with the same proportions and seed.
allc['y'] = allc['category'].map(LABEL_INDEX)
bench = pd.concat([g.sample(n=round(20000 * len(g) / len(allc)), random_state=42) for _, g in allc.groupby('category')])
b_tr, b_tmp = train_test_split(bench, test_size=0.30, stratify=bench['y'], random_state=42)
b_va, b_te = train_test_split(b_tmp, test_size=0.50, stratify=b_tmp['y'], random_state=42)
res['B_majority'] = majority(b_te['y'].values, b_tr['y'].values)
r, _ = fit_eval(b_tr['full_text'], b_tr['y'], b_te['full_text'], b_te['y'].values, balanced=True)
res['B_tfidf_lr_balanced'] = dict(r, n_train=len(b_tr), n_test=len(b_te))
print('B', r['macro_f1'], flush=True)

json.dump(res, open(f'{OUT}/a04_baselines.json', 'w'), indent=2)
print('done', round(time.time() - t0), 's')
