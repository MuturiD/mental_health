"""
a02_mentalbert_inference.py - re-runs the DEPLOYED MentalBERT checkpoint (no training)
on CPU over the final held-out test set and a stratified validation sample, and saves
the logits so that calibration, threshold / prior-correction and error analyses
(examiner corrections 9-12) can be computed from real predictions.

CPU budget: a random 6,000-post validation sample (for calibration) and a random
15,000-post test sample (random_state=42). Set n_sample=None to score everything.

Usage: py a02_mentalbert_inference.py <data_dir> <model_dir> <out_dir> [limit]
"""
import sys, time, json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DATA, MODEL, OUT = sys.argv[1:4]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
LABEL_INDEX = {'Anxiety': 0, 'Bipolar Disorder': 1, 'Depression': 2, 'Schizophrenia': 3}
torch.set_num_threads(8)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()


def run(texts, bs=32):
    order = np.argsort([len(t) for t in texts])
    logits = np.zeros((len(texts), 4), dtype=np.float32)
    t0 = time.time()
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=256, padding=True, return_tensors='pt')
        with torch.inference_mode():
            logits[idx] = model(**enc).logits.numpy()
        if (i // bs) % 100 == 0:
            done = i + len(idx)
            print(f'  {done:,}/{len(texts):,}  {done / (time.time() - t0):.1f} posts/s', flush=True)
    return logits, time.time() - t0


meta = {}
for name, n_sample in (('val', 6000), ('test', 15000)):  # random subsamples: CPU runs ~3.7 posts/s
    d = pd.read_csv(f'{DATA}/processed/{name}.csv', usecols=['full_text', 'category', 'created_utc', 'post_id'])
    d['full_text'] = d['full_text'].fillna('')
    if n_sample:
        d = d.sample(n_sample, random_state=42)  # simple random = stratified in expectation
    if LIMIT:
        d = d.sample(LIMIT, random_state=0)
    d['label'] = d['category'].map(LABEL_INDEX)
    print(name, len(d))
    lg, secs = run(d['full_text'].tolist())
    np.save(f'{OUT}/logits_{name}.npy', lg)
    d[['post_id', 'label', 'created_utc']].to_csv(f'{OUT}/meta_{name}.csv', index=False)
    acc = float((lg.argmax(1) == d['label'].values).mean())
    meta[name] = {'n': len(d), 'seconds': round(secs, 1), 'posts_per_s': round(len(d) / secs, 1), 'accuracy': round(acc, 4)}
    print(name, meta[name], flush=True)
    if LIMIT:
        break
json.dump(meta, open(f'{OUT}/a02_inference_meta{"_trial" if LIMIT else ""}.json', 'w'), indent=2)
