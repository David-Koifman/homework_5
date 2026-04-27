import json
import re
import string
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import Counter

import torch
from transformers import pipeline

MIRAGE_DIR = Path('/Users/uni/homework13April/mirage')
OUT_DIR = Path('/Users/uni/homework13April')

# ── 1. Load sample + oracle ───────────────────────────────────────────────────

with open(OUT_DIR / 'sample_1000.json') as f:
    sample = json.load(f)

with open(MIRAGE_DIR / 'oracle.json') as f:
    oracle = json.load(f)

print(f'Sample: {len(sample)} queries')
print(f'Oracle: {len(oracle)} entries')
print(f'Example passage: {oracle[sample[0]["query_id"]]["doc_chunk"][:200]}')

# ── 2. Metric functions (same as step 1) ──────────────────────────────────────

def normalize(text):
    text = text.lower()
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ' '.join(text.split())
    return text

def em_squad(prediction, gold_answers):
    pred_norm = normalize(prediction)
    return int(any(pred_norm == normalize(g) for g in gold_answers))

def f1_squad(prediction, gold_answers):
    pred_tokens = normalize(prediction).split()
    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = normalize(gold).split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1

def em_strict(prediction, gold_answers):
    return em_squad(prediction, gold_answers)

def em_loose(prediction, gold_answers):
    pred_norm = normalize(prediction)
    for gold in gold_answers:
        gold_norm = normalize(gold)
        if gold_norm in pred_norm or pred_norm in gold_norm:
            return 1
    return 0

def compute_all_metrics(predictions, sample):
    em_scores, f1_scores, strict_scores, loose_scores = [], [], [], []
    for item in sample:
        qid = item['query_id']
        pred = predictions.get(qid, '')
        golds = item['answer']
        em_scores.append(em_squad(pred, golds))
        f1_scores.append(f1_squad(pred, golds))
        strict_scores.append(em_strict(pred, golds))
        loose_scores.append(em_loose(pred, golds))
    return {
        'EM':        float(np.mean(em_scores)),
        'F1':        float(np.mean(f1_scores)),
        'EM-strict': float(np.mean(strict_scores)),
        'EM-loose':  float(np.mean(loose_scores)),
    }

print('Metric functions ready.')

# ── 3. Load extractive QA model ───────────────────────────────────────────────

MODEL_NAME = 'deepset/roberta-base-squad2'
print(f'Loading {MODEL_NAME}...')

qa_pipeline = pipeline(
    'question-answering',
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device='cpu',
)
print('Model loaded.')

# ── 4. Run extractive QA (oracle mode) ───────────────────────────────────────

PREDS_PATH = OUT_DIR / 'step2_predictions.json'

if PREDS_PATH.exists():
    with open(PREDS_PATH) as f:
        predictions = json.load(f)
    print(f'Loaded existing predictions: {len(predictions)}')
else:
    predictions = {}
    for item in tqdm(sample, desc='Step 2 extractive QA'):
        qid = item['query_id']
        passage = oracle[qid]['doc_chunk']
        question = item['query']
        try:
            result = qa_pipeline(question=question, context=passage, max_answer_len=30)
            predictions[qid] = result['answer']
        except Exception as e:
            predictions[qid] = ''
            print(f'Error on {qid}: {e}')

    with open(PREDS_PATH, 'w') as f:
        json.dump(predictions, f)
    print(f'Done. Saved {len(predictions)} predictions.')

# Show examples
print('\n=== Examples ===')
for item in sample[:5]:
    qid = item['query_id']
    passage = oracle[qid]['doc_chunk']
    print(f'Q:       {item["query"]}')
    print(f'Passage: {passage[:150]}...')
    print(f'Pred:    {predictions[qid]}')
    print(f'Gold:    {item["answer"]}')
    print()

# ── 5. Compute EM/F1/EM-strict/EM-loose ──────────────────────────────────────

metrics = compute_all_metrics(predictions, sample)
print('Metrics (without BERTScore):')
for k, v in metrics.items():
    print(f'  {k}: {v:.4f}')

# ── 6. BERTScore ─────────────────────────────────────────────────────────────

try:
    from bert_score import score as bert_score_fn
    preds_list = [predictions.get(item['query_id'], '') for item in sample]
    refs_list  = [item['answer'][0] for item in sample]
    P, R, F = bert_score_fn(preds_list, refs_list, lang='en', verbose=True, device='cpu')
    metrics['BERTScore'] = float(F.mean().item())
    print(f'BERTScore F1: {metrics["BERTScore"]:.4f}')
except Exception as e:
    print(f'BERTScore failed: {e}')
    metrics['BERTScore'] = None

# ── 7. Save results ───────────────────────────────────────────────────────────

output = {
    'step': 2,
    'model': MODEL_NAME,
    'mode': 'extractive',
    'context': 'oracle',
    'n_queries': len(sample),
    'metrics': metrics,
}
with open(OUT_DIR / 'step2_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print('\n=== FINAL RESULTS ===')
print(json.dumps(output, indent=2))
print('Saved to step2_results.json')
