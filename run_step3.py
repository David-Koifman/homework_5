import json
import re
import string
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MIRAGE_DIR = Path('/Users/uni/homework13April/mirage')
OUT_DIR = Path('/Users/uni/homework13April')

device = 'cpu'  # Qwen3 MPS has matmul issues
print('Device:', device)

# ── 1. Load sample + oracle ───────────────────────────────────────────────────

with open(OUT_DIR / 'sample_1000.json') as f:
    sample = json.load(f)

with open(MIRAGE_DIR / 'oracle.json') as f:
    oracle = json.load(f)

print(f'Sample: {len(sample)} queries')

# ── 2. Metric functions ───────────────────────────────────────────────────────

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

# ── 3. Load model ─────────────────────────────────────────────────────────────

MODEL_NAME = 'Qwen/Qwen3-1.7B'
print('Loading model...')
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map=device,
    trust_remote_code=True,
)
model.eval()
print('Model loaded.')

# ── 4. Inference function ─────────────────────────────────────────────────────

def run_llm(question, context=None):
    if context:
        user_msg = f"Only output the final answer. No steps, no explanation. Context: {context} Question: {question} Answer:"
    else:
        user_msg = f"Only output the final answer. No steps, no explanation. {question} Answer:"

    messages = [{"role": "user", "content": user_msg}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors='pt').to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=15,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

# Sanity check
item0 = sample[0]
passage0 = oracle[item0['query_id']]['doc_chunk']
ans0 = run_llm(item0['query'], context=passage0)
print(f'\nSanity check:')
print(f'Q:       {item0["query"]}')
print(f'Passage: {passage0[:150]}...')
print(f'Pred:    {ans0}')
print(f'Gold:    {item0["answer"]}')

# ── 5. Run inference ──────────────────────────────────────────────────────────

PREDS_PATH = OUT_DIR / 'step3_predictions.json'

if PREDS_PATH.exists():
    with open(PREDS_PATH) as f:
        predictions = json.load(f)
    print(f'\nLoaded existing predictions: {len(predictions)}')
else:
    predictions = {}
    for item in tqdm(sample, desc='Step 3 open-book QA'):
        qid = item['query_id']
        passage = oracle[qid]['doc_chunk']
        predictions[qid] = run_llm(item['query'], context=passage)
    with open(PREDS_PATH, 'w') as f:
        json.dump(predictions, f)
    print(f'\nDone. Saved {len(predictions)} predictions.')

# Show examples
print('\n=== Examples ===')
for item in sample[:5]:
    qid = item['query_id']
    print(f'Q:    {item["query"]}')
    print(f'Pred: {predictions[qid]}')
    print(f'Gold: {item["answer"]}')
    print()

# ── 6. Compute metrics ────────────────────────────────────────────────────────

metrics = compute_all_metrics(predictions, sample)
print('Metrics (without BERTScore):')
for k, v in metrics.items():
    print(f'  {k}: {v:.4f}')

# ── 7. BERTScore ─────────────────────────────────────────────────────────────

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

# ── 8. Save ───────────────────────────────────────────────────────────────────

output = {
    'step': 3,
    'model': MODEL_NAME,
    'mode': 'open-book generative',
    'context': 'oracle',
    'n_queries': len(sample),
    'metrics': metrics,
}
with open(OUT_DIR / 'step3_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print('\n=== FINAL RESULTS ===')
print(json.dumps(output, indent=2))
print('Saved to step3_results.json')
