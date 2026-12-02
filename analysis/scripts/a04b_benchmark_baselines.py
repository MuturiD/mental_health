"""
a04b_benchmark_baselines.py - majority and TF-IDF baselines on the EXACT benchmark protocol
(the same 20,001-post sample and 14,000 / 3,000 / 3,001 split as the four transformers),
so that the baselines sit in the same table as Table 4.3.
Usage: py a04b_benchmark_baselines.py <data_dir> <out_dir>
"""
import sys, re, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

DATA, OUT = sys.argv[1:3]


def clean_text(text):
    if not isinstance(text, str): return ''
    text = re.sub(r'http\S+|www\.\S+', '', text); text = re.sub(r'&amp;|&lt;|&gt;|&quot;', ' ', text)
    text = re.sub(r'\[deleted\]|\[removed\]', '', text, flags=re.IGNORECASE); text = re.sub(r'[^\w\s\'\-\.]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip().lower()


CMAP = {'depression': 'Depression', 'Anxiety': 'Anxiety', 'bipolar': 'Bipolar Disorder', 'schizophrenia': 'Schizophrenia'}
df = pd.read_csv(f'{DATA}/raw/mental_disorders_reddit.csv', usecols=['title', 'selftext', 'subreddit'])
df['category'] = df['subreddit'].map(CMAP); df = df[df['category'].notna()].reset_index(drop=True)
df['full_text'] = (df['title'].fillna('') + ' ' + df['selftext'].fillna('')).apply(clean_text)
df = df[df['full_text'].str.split().str.len() >= 10].drop_duplicates('full_text').reset_index(drop=True)
cats = sorted(df['category'].unique()); df['label'] = df['category'].map({c: i for i, c in enumerate(cats)})
bench = pd.concat([g.sample(n=min(len(g), max(200, round(20000 * len(g) / len(df)))), random_state=42)
                   for _, g in df.groupby('category')]).reset_index(drop=True)
tr, tmp = train_test_split(bench, test_size=0.30, stratify=bench['label'], random_state=42)
va, te = train_test_split(tmp, test_size=0.50, stratify=tmp['label'], random_state=42)
res = {'n_train': len(tr), 'n_test': len(te)}
maj = np.bincount(tr['label']).argmax(); p = np.full(len(te), maj)
res['majority'] = {'macro_f1': round(f1_score(te['label'], p, average='macro'), 4), 'accuracy': round(accuracy_score(te['label'], p), 4)}
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
X, Xt = vec.fit_transform(tr['full_text']), vec.transform(te['full_text'])
for name, cw in (('tfidf_lr_balanced', 'balanced'), ('tfidf_lr_unweighted', None)):
    clf = LogisticRegression(max_iter=2000, C=4.0, class_weight=cw, random_state=42).fit(X, tr['label'])
    p = clf.predict(Xt)
    res[name] = {'macro_f1': round(f1_score(te['label'], p, average='macro'), 4), 'accuracy': round(accuracy_score(te['label'], p), 4)}
json.dump(res, open(f'{OUT}/a04b_benchmark_baselines.json', 'w'), indent=2)
print(res)
