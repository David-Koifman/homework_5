"""
Compute MiniLM dense and mixture rankings for the 1000 sample queries.
Saves top-1 and top-5 doc_chunks for each ranker to mirage_rankings.json.
Used by step 4 (top-1) and step 5 (top-5).
"""
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

import torch
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

MIRAGE_DIR = Path('/Users/uni/homework13April/mirage')
OUT_DIR = Path('/Users/uni/homework13April')

device = 'mps' if torch.backends.mps.is_available() else 'cpu'
print('Device:', device)

# ── 1. Load data ──────────────────────────────────────────────────────────────

with open(OUT_DIR / 'sample_1000.json') as f:
    sample = json.load(f)

with open(MIRAGE_DIR / 'doc_pool.json') as f:
    doc_pool = json.load(f)

# Group docs by query_id
docs_by_query = defaultdict(list)
for doc in doc_pool:
    docs_by_query[doc['mapped_id']].append(doc)

print(f'Sample: {len(sample)} queries')
print(f'Doc pool: {len(doc_pool)} chunks')

# ── 2. Load MiniLM ────────────────────────────────────────────────────────────

MODEL_NAME = 'sentence-transformers/multi-qa-MiniLM-L6-cos-v1'
print(f'Loading {MODEL_NAME}...')
model = SentenceTransformer(MODEL_NAME, device=device)
print('Model loaded.')

# ── 3. Helper: minmax normalize ───────────────────────────────────────────────

def minmax(scores):
    mn, mx = scores.min(), scores.max()
    if mx == mn:
        return np.zeros_like(scores)
    return (scores - mn) / (mx - mn)

# ── 4. Compute rankings ───────────────────────────────────────────────────────

rankings = {
    'dense':   {},   # query_id -> [doc_chunk_rank1, ..., doc_chunk_rank5]
    'mixture': {},
}

ALPHA = 0.2  # best alpha from HA4

for item in tqdm(sample, desc='Computing rankings'):
    qid = item['query_id']
    query = item['query']
    docs = docs_by_query[qid]

    if not docs:
        rankings['dense'][qid] = []
        rankings['mixture'][qid] = []
        continue

    # Deduplicate by doc_name (keep first chunk per doc_name)
    seen = {}
    for doc in docs:
        if doc['doc_name'] not in seen:
            seen[doc['doc_name']] = doc
    unique_docs = list(seen.values())

    chunks = [d['doc_chunk'] for d in unique_docs]

    # Encode query + docs
    query_emb = model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
    doc_embs = model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)

    # Dense: cosine similarity
    cosine_scores = doc_embs @ query_emb

    # Mixture: BM25 + cosine
    tokenized = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = np.array(bm25.get_scores(query.lower().split()))

    bm25_norm = minmax(bm25_scores)
    cosine_norm = minmax(cosine_scores)
    mixture_scores = ALPHA * bm25_norm + (1 - ALPHA) * cosine_norm

    # Rank
    dense_order   = np.argsort(cosine_scores)[::-1]
    mixture_order = np.argsort(mixture_scores)[::-1]

    rankings['dense'][qid]   = [chunks[i] for i in dense_order]
    rankings['mixture'][qid] = [chunks[i] for i in mixture_order]

# ── 5. Save ───────────────────────────────────────────────────────────────────

with open(OUT_DIR / 'mirage_rankings.json', 'w') as f:
    json.dump(rankings, f)

print(f'\nSaved rankings for {len(rankings["dense"])} queries.')
print('Keys: dense, mixture')
print('Each value: list of doc_chunks in ranked order (index 0 = top-1)')

# Quick check
item0 = sample[0]
qid0 = item0['query_id']
print(f'\nExample — Q: {item0["query"]}')
print(f'Gold: {item0["answer"]}')
print(f'Dense top-1: {rankings["dense"][qid0][0][:150]}...')
print(f'Mixture top-1: {rankings["mixture"][qid0][0][:150]}...')
