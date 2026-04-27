"""
Step 4: Top-1 retrieved passage from 2 HA4 rankers as context.
Models: RoBERTa (extractive) + Qwen3 (generative)
Rankers: MiniLM dense, MiniLM mixture (alpha=0.2)
"""
import json
import re
import string
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

OUT_DIR = Path('/Users/uni/homework13April')

# ── 1. Load data ──────────────────────────────────────────────────────────────

with open(OUT_DIR / 'sample_1000.json') as f:
    sample = json.load(f)

with open(OUT_DIR / 'mirage_rankings.json') as f:
    rankings = json.load(f)

print(f'Sample: {len(sample)} queries')
print(f'Rankers available: {list(rankings.keys())}')

# ── 2. Metric functions ───────────────────────────────────────────────────────

def normalize(text):
    text = text.lower()
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return ' '.join(text.split())

def em_squad(prediction, gold_answers):
    return int(any(normalize(prediction) == normalize(g) for g in gold_answers))

def f1_squad(prediction, gold_answers):
    pred_tokens = normalize(prediction).split()
    best_f1 = 0.0
    for gold in gold_answers:
        gold_tokens = normalize(gold).split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        p = num_same / len(pred_tokens)
        r = num_same / len(gold_tokens)
        best_f1 = max(best_f1, 2 * p * r / (p + r))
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

def compute_metrics(predictions, sample):
    em, f1, strict, loose = [], [], [], []
    for item in sample:
        qid = item['query_id']
        pred = predictions.get(qid, '')
        golds = item['answer']
        em.append(em_squad(pred, golds))
        f1.append(f1_squad(pred, golds))
        strict.append(em_strict(pred, golds))
        loose.append(em_loose(pred, golds))
    return {
        'EM': float(np.mean(em)),
        'F1': float(np.mean(f1)),
        'EM-strict': float(np.mean(strict)),
        'EM-loose': float(np.mean(loose)),
    }

def add_bertscore(predictions, sample, metrics):
    from bert_score import score as bscore
    preds = [predictions.get(item['query_id'], '') for item in sample]
    refs  = [item['answer'][0] for item in sample]
    _, _, F = bscore(preds, refs, lang='en', verbose=True, device='cpu')
    metrics['BERTScore'] = float(F.mean().item())
    return metrics

print('Metrics ready.')

# ── 3. RoBERTa extractive on top-1 ───────────────────────────────────────────

ROBERTA_MODEL = 'deepset/roberta-base-squad2'
print(f'\nLoading {ROBERTA_MODEL}...')
qa_pipe = pipeline('question-answering', model=ROBERTA_MODEL, device='cpu')
print('RoBERTa loaded.')

all_results = []

for ranker in ['dense', 'mixture']:
    preds_path = OUT_DIR / f'step4_roberta_{ranker}_predictions.json'

    if preds_path.exists():
        with open(preds_path) as f:
            predictions = json.load(f)
        print(f'Loaded existing RoBERTa {ranker} predictions.')
    else:
        predictions = {}
        for item in tqdm(sample, desc=f'RoBERTa top-1 {ranker}'):
            qid = item['query_id']
            ranked = rankings[ranker].get(qid, [])
            passage = ranked[0] if ranked else ''
            try:
                result = qa_pipe(question=item['query'], context=passage, max_answer_len=30)
                predictions[qid] = result['answer']
            except Exception:
                predictions[qid] = ''
        with open(preds_path, 'w') as f:
            json.dump(predictions, f)
        print(f'Saved RoBERTa {ranker} predictions.')

    metrics = compute_metrics(predictions, sample)
    metrics = add_bertscore(predictions, sample, metrics)

    result = {
        'step': 4,
        'model': 'deepset/roberta-base-squad2',
        'mode': 'extractive',
        'ranker': f'MiniLM-{ranker}',
        'context': 'top-1 retrieved',
        'n_queries': len(sample),
        'metrics': metrics,
    }
    all_results.append(result)
    print(f'\nRoBERTa {ranker}: {metrics}')

# ── 4. Qwen generative on top-1 ──────────────────────────────────────────────

QWEN_MODEL = 'Qwen/Qwen3-1.7B'
print(f'\nLoading {QWEN_MODEL} on MPS...')
tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    QWEN_MODEL,
    torch_dtype=torch.float32,
    device_map='mps',
    trust_remote_code=True,
    attn_implementation='eager',
)
model.eval()
print('Qwen loaded on MPS.')

def run_llm(question, context):
    user_msg = f"Only output the final answer. No steps, no explanation. Context: {context} Question: {question} Answer:"
    messages = [{"role": "user", "content": user_msg}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors='pt').to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=15, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

for ranker in ['dense', 'mixture']:
    preds_path = OUT_DIR / f'step4_qwen_{ranker}_predictions.json'

    if preds_path.exists():
        with open(preds_path) as f:
            predictions = json.load(f)
        print(f'Loaded existing Qwen {ranker} predictions.')
    else:
        predictions = {}
        for item in tqdm(sample, desc=f'Qwen top-1 {ranker}'):
            qid = item['query_id']
            ranked = rankings[ranker].get(qid, [])
            passage = ranked[0] if ranked else ''
            predictions[qid] = run_llm(item['query'], passage)
        with open(preds_path, 'w') as f:
            json.dump(predictions, f)
        print(f'Saved Qwen {ranker} predictions.')

    metrics = compute_metrics(predictions, sample)
    metrics = add_bertscore(predictions, sample, metrics)

    result = {
        'step': 4,
        'model': 'Qwen/Qwen3-1.7B',
        'mode': 'generative',
        'ranker': f'MiniLM-{ranker}',
        'context': 'top-1 retrieved',
        'n_queries': len(sample),
        'metrics': metrics,
    }
    all_results.append(result)
    print(f'\nQwen {ranker}: {metrics}')

# ── 5. Save all results ───────────────────────────────────────────────────────

with open(OUT_DIR / 'step4_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print('\n=== STEP 4 FINAL RESULTS ===')
for r in all_results:
    print(f"{r['model'].split('/')[1]} | {r['ranker']} | {r['mode']}")
    for k, v in r['metrics'].items():
        print(f"  {k}: {v:.4f}")
    print()
print('Saved to step4_results.json')
