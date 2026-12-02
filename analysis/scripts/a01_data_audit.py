"""
a01_data_audit.py - examiner corrections 4, 7, 8 (data audit, split manifest, leakage checks).

Reproduces the cleaning pipeline step by step, accounts for every removed post by
step and class, rebuilds the 20,001-post benchmark sample and the 55,855-post
production training sample exactly as the notebooks did, and checks overlap between
the benchmark sample and the final held-out test set, plus near-duplicate and
explicit-label-cue checks.

Usage:  py a01_data_audit.py <pipeline_data_dir> <out_dir>
"""
import json, re, sys, hashlib, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = sys.argv[1]
OUT = sys.argv[2]
t0 = time.time()
log = {}

CATEGORY_MAP = {'depression': 'Depression', 'Anxiety': 'Anxiety',
                'bipolar': 'Bipolar Disorder', 'schizophrenia': 'Schizophrenia'}
LABEL_INDEX = {'Anxiety': 0, 'Bipolar Disorder': 1, 'Depression': 2, 'Schizophrenia': 3}


def clean_text(text):  # identical to notebook 01
    if not isinstance(text, str):
        return ''
    text = re.sub(r'http\S+|www\.\S+', '', text)
    text = re.sub(r'&amp;|&lt;|&gt;|&quot;', ' ', text)
    text = re.sub(r'\[deleted\]|\[removed\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'[^\w\s\'\-\.]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip().lower()


# ---------------------------------------------------------------- 1. raw fields
raw = pd.read_csv(f'{DATA}/raw/mental_disorders_reddit.csv', low_memory=False)
log['raw_rows'] = len(raw)
log['raw_columns'] = raw.columns.tolist()
log['raw_by_subreddit'] = raw['subreddit'].value_counts().to_dict()
st = raw['selftext']
log['missing'] = {
    'title_null': int(raw['title'].isna().sum()),
    'selftext_null': int(st.isna().sum()),
    'selftext_removed_marker': int(st.fillna('').str.strip().str.lower().eq('[removed]').sum()),
    'selftext_deleted_marker': int(st.fillna('').str.strip().str.lower().eq('[deleted]').sum()),
    'created_utc_null': int(pd.to_numeric(raw['created_utc'], errors='coerce').isna().sum()),
    'over_18_true': int(raw['over_18'].astype(str).str.lower().eq('true').sum()),
}
log['author_field_present'] = any(c.lower() in ('author', 'author_id', 'user', 'username') for c in raw.columns)
ts = pd.to_datetime(pd.to_numeric(raw['created_utc'], errors='coerce'), unit='s', utc=True)
log['raw_date_range'] = [str(ts.min()), str(ts.max())]

# ---------------------------------------------------------------- 2. cleaning, step by step
df = raw.copy()
df['category'] = df['subreddit'].map(CATEGORY_MAP)
steps = []
steps.append(('raw', df['subreddit'].value_counts().to_dict()))
df = df[df['category'].notna()].reset_index(drop=True)
steps.append(('mapped_4_subreddits', df['category'].value_counts().to_dict()))
df['title'] = df['title'].fillna('')
df['selftext'] = df['selftext'].fillna('')
df['full_text'] = (df['title'] + ' ' + df['selftext']).apply(clean_text)
df['word_count'] = df['full_text'].str.split().str.len()
df = df[df['word_count'] >= 10]
steps.append(('after_min_10_words', df['category'].value_counts().to_dict()))
dup_mask = df.duplicated('full_text')
# duplicates that are in a *different* category from the first copy (cross-posted / label conflict)
first_cat = df.drop_duplicates('full_text').set_index('full_text')['category']
dups = df[dup_mask]
log['exact_duplicates_removed'] = int(dup_mask.sum())
log['exact_duplicates_cross_category'] = int((dups['full_text'].map(first_cat) != dups['category']).sum())
df = df[~dup_mask].reset_index(drop=True)
steps.append(('after_exact_dedup', df['category'].value_counts().to_dict()))
log['cleaning_steps'] = steps
log['cleaned_rows'] = len(df)
df['created_utc'] = pd.to_numeric(df['created_utc'], errors='coerce')
cl_ts = pd.to_datetime(df['created_utc'], unit='s', utc=True)
log['cleaned_by_year'] = cl_ts.dt.year.value_counts().sort_index().to_dict()
log['cleaned_date_range'] = [str(cl_ts.min()), str(cl_ts.max())]
print('cleaning done', len(df), round(time.time() - t0), 's')

# ---------------------------------------------------------------- 3. benchmark sample (notebook 01, cell 13/15)
df['label'] = df['category'].map({c: i for i, c in enumerate(sorted(df['category'].unique()))})
SAMPLE_SIZE, MIN_PER_CLASS = 20000, 200
bench = pd.concat([g.sample(n=min(len(g), max(MIN_PER_CLASS, round(SAMPLE_SIZE * len(g) / len(df)))),
                            random_state=42) for _, g in df.groupby('category')]).reset_index(drop=True)
b_tr, b_tmp = train_test_split(bench, test_size=0.30, stratify=bench['label'], random_state=42)
b_va, b_te = train_test_split(b_tmp, test_size=0.50, stratify=b_tmp['label'], random_state=42)
log['benchmark'] = {
    'n': len(bench), 'by_class': bench['category'].value_counts().to_dict(),
    'train': len(b_tr), 'val': len(b_va), 'test': len(b_te),
    'test_by_class': b_te['category'].value_counts().to_dict(),
    'matches_notebook_counts': bench['category'].value_counts().to_dict() ==
        {'Anxiety': 9324, 'Depression': 7529, 'Bipolar Disorder': 2274, 'Schizophrenia': 874},
}

# ---------------------------------------------------------------- 4. final splits on disk
cols = ['full_text', 'category', 'created_utc', 'post_id']
tr = pd.read_csv(f'{DATA}/processed/train.csv', usecols=cols)
va = pd.read_csv(f'{DATA}/processed/val.csv', usecols=cols)
te = pd.read_csv(f'{DATA}/processed/test.csv', usecols=cols)
for d in (tr, va, te):
    d['full_text'] = d['full_text'].fillna('')
log['final_splits'] = {n: {'n': len(d), 'by_class': d['category'].value_counts().to_dict()}
                       for n, d in (('train', tr), ('val', va), ('test', te))}
total = len(tr) + len(va) + len(te)
log['final_splits']['total'] = total
log['final_splits']['pct'] = [round(len(d) / total * 100, 2) for d in (tr, va, te)]

ttext, vtext, etext = set(tr['full_text']), set(va['full_text']), set(te['full_text'])
log['exact_overlap'] = {'train_test': len(ttext & etext), 'train_val': len(ttext & vtext), 'val_test': len(vtext & etext)}
log['split_texts_subset_of_cleaned'] = len((ttext | vtext | etext) - set(df['full_text']))

# benchmark posts that fall inside the final splits
bt = {n: set(d['full_text']) for n, d in (('bench_train', b_tr), ('bench_val', b_va), ('bench_test', b_te))}
log['benchmark_in_final_test'] = {n: len(s & etext) for n, s in bt.items()}
log['benchmark_in_final_train'] = {n: len(s & ttext) for n, s in bt.items()}

# ---------------------------------------------------------------- 5. production training sample (notebook 02)
tr['label'] = tr['category'].map(LABEL_INDEX)
per_class = 60000 // 4
prod = pd.concat([g.sample(min(len(g), per_class), random_state=42) for _, g in tr.groupby('label')])
counts = prod['label'].value_counts().sort_index()
w = {list(LABEL_INDEX)[i]: round(len(prod) / (4 * counts[i]), 4) for i in range(4)}
log['production_sample'] = {'n': len(prod), 'by_class': {list(LABEL_INDEX)[i]: int(counts[i]) for i in range(4)},
                            'class_weights_used': w,
                            'class_share_pct': {list(LABEL_INDEX)[i]: round(counts[i] / len(prod) * 100, 2) for i in range(4)}}
full_counts = tr['label'].value_counts().sort_index()
log['train_split_class_weights_if_full'] = {list(LABEL_INDEX)[i]: round(len(tr) / (4 * full_counts[i]), 4) for i in range(4)}
log['test_class_share_pct'] = (te['category'].value_counts(normalize=True) * 100).round(2).to_dict()
prod[['post_id']].to_csv(f'{OUT}/manifest_production_train_ids.csv', index=False)

# ---------------------------------------------------------------- 6. near-duplicate checks (train vs test)
def norm(s):
    s = re.sub(r'[^a-z ]', ' ', s)
    return ' '.join(s.split())

def h(s):
    return hashlib.md5(s.encode()).hexdigest()

tr_norm = set(tr['full_text'].map(lambda s: h(norm(s))))
te_norm = te['full_text'].map(lambda s: h(norm(s)))
pre_tr = set(tr['full_text'].map(lambda s: h(' '.join(norm(s).split()[:25]))))
te_pre = te['full_text'].map(lambda s: h(' '.join(norm(s).split()[:25])))
log['near_duplicate'] = {
    'test_posts_normalised_text_in_train': int(te_norm.isin(tr_norm).sum()),
    'test_posts_first25words_in_train': int(te_pre.isin(pre_tr).sum()),
}
# same check against the production training sample only (what the deployed model actually saw)
prod_norm = set(prod['full_text'].map(lambda s: h(norm(s))))
prod_pre = set(prod['full_text'].map(lambda s: h(' '.join(norm(s).split()[:25]))))
log['near_duplicate']['test_posts_normalised_text_in_production_sample'] = int(te_norm.isin(prod_norm).sum())
log['near_duplicate']['test_posts_first25words_in_production_sample'] = int(te_pre.isin(prod_pre).sum())

# TF-IDF cosine nearest neighbour of a random 2,000 test posts against the production sample
from sklearn.feature_extraction.text import TfidfVectorizer
rng = np.random.RandomState(42)
samp = te.sample(2000, random_state=42)
vec = TfidfVectorizer(min_df=2, sublinear_tf=True).fit(prod['full_text'])
A = vec.transform(samp['full_text']); B = vec.transform(prod['full_text'])
best = np.zeros(A.shape[0])
for i in range(0, A.shape[0], 250):
    best[i:i + 250] = (A[i:i + 250] @ B.T).max(axis=1).toarray().ravel()
log['near_duplicate']['tfidf_nn_2000_test_vs_prod'] = {
    'max_cos_ge_0.9': int((best >= 0.9).sum()), 'max_cos_ge_0.8': int((best >= 0.8).sum()),
    'max_cos_ge_0.7': int((best >= 0.7).sum()), 'median_max_cos': round(float(np.median(best)), 3)}
print('near-dup done', round(time.time() - t0), 's')

# ---------------------------------------------------------------- 7. explicit label cues
CUES = {'Anxiety': r'\banxi\w*', 'Depression': r'\bdepress\w*',
        'Bipolar Disorder': r'\bbipolar\b|\bmania\b|\bmanic\b|\bhypomani\w*',
        'Schizophrenia': r'\bschizo\w*|\bpsychos[ie]s\b|\bpsychotic\b'}
cue_tab = {}
for c, pat in CUES.items():
    rx = re.compile(pat)
    cue_tab[c] = {k: round(te.loc[te['category'] == k, 'full_text'].str.contains(rx).mean() * 100, 1)
                  for k in LABEL_INDEX}
log['cue_rate_pct_test'] = cue_tab  # cue_tab[cue][true_class] = % of posts of true_class containing cue
log['subreddit_mention_pct_test'] = round(te['full_text'].str.contains(r'\br\s?/?\s?(anxiety|depression|bipolar|schizophrenia)\b').mean() * 100, 2)

# ---------------------------------------------------------------- 8. tokenizer truncation (MentalBERT/BERT uncased vocab)
try:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(sys.argv[3]); tok.no_truncation(); tok.no_padding()
    enc = tok.encode_batch(te['full_text'].tolist())
    lens = np.array([len(e.ids) for e in enc])  # includes [CLS]/[SEP]
    by_cls = {k: round(float((lens[te['category'].values == k] > 256).mean() * 100), 1) for k in LABEL_INDEX}
    log['truncation_mentalbert_test'] = {'pct_over_256': round(float((lens > 256).mean() * 100), 1),
                                         'pct_over_512': round(float((lens > 512).mean() * 100), 1),
                                         'median_tokens': int(np.median(lens)), 'p90_tokens': int(np.percentile(lens, 90)),
                                         'by_class_pct_over_256': by_cls}
except Exception as e:
    log['truncation_mentalbert_test'] = f'skipped: {e}'

# ---------------------------------------------------------------- 9. temporal profile of test set
tt = pd.to_datetime(te['created_utc'], unit='s', utc=True)
log['test_by_year'] = tt.dt.year.value_counts().sort_index().to_dict()
log['test_after_2021_10_15'] = int((tt >= pd.Timestamp('2021-10-15', tz='UTC')).sum())

json.dump(log, open(f'{OUT}/a01_data_audit.json', 'w'), indent=2, default=str)
pd.DataFrame({'post_id': te['post_id']}).to_csv(f'{OUT}/manifest_final_test_ids.csv', index=False)
print('done', round(time.time() - t0), 's')
