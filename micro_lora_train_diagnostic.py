"""Evaluate existing pilot adapters on exact training prompts; never updates weights."""
from pathlib import Path
import collections
import hashlib
import json
import re
import statistics
import time
import zipfile
import micro_lora_experiment as e

BASE = Path('/kaggle/working')
RUN = BASE / 'micro_lora_results/pilot-c3a12561b931'
OUT = BASE / 'micro_lora_train_diagnostic'
OUT.mkdir(exist_ok=True)
records = {r['id']: r for r in json.loads((BASE / 'micro_lora_records.json').read_text())}
paths = sorted((RUN / 'adapters').glob('*/adapter_model.safetensors'))
assert len(paths) == 18, f'Need saved pilot adapters, found {len(paths)}'
hashes = {str(p.relative_to(RUN)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
e.load_gpu_stack()
model, tokenizer, letters = e.load_model()
torch = e.torch
rows = e.read_jsonl(OUT / 'results.jsonl')
done = {r['row_id'] for r in rows}
start = time.perf_counter()


def score_target(question, target, name, memory=None):
    prefix = e.prompt_ids(tokenizer, question, memory)
    target_ids = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    name_len = len(tokenizer.encode(name, add_special_tokens=False))
    # Canonical targets begin with the name followed by a period. Verify token boundary.
    assert target_ids[:name_len] == tokenizer.encode(name, add_special_tokens=False)
    ids = torch.tensor([prefix + target_ids], device='cuda')
    positions = torch.arange(len(prefix)-1, len(prefix)+len(target_ids)-1, device='cuda')
    gold = torch.tensor(target_ids, device='cuda')
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                       logits_to_keep=positions).logits[0].float()
        losses = torch.nn.functional.cross_entropy(logits, gold, reduction='none')
        correct = logits.argmax(-1).eq(gold)
    return dict(target_nll=float(losses.mean()), name_nll=float(losses[:name_len].mean()),
                suffix_nll=float(losses[name_len:].mean()), name_tokens=name_len,
                name_teacher_forced_accuracy=float(correct[:name_len].float().mean()),
                first_name_token_p=float(torch.exp(-losses[0])))


def cases(record):
    result = []
    for qi, stem in enumerate(record['train_questions']):
        result.append(dict(qid=f'train{qi}-open', source_q=qi, format='open',
                           question=e.make_question(stem), expected=record['answer']))
        for rotation in range(4):
            options = e.option_order(record['options'], record['id']+f'-train-{qi}', rotation)
            result.append(dict(qid=f'train{qi}-mcq-r{rotation}', source_q=qi, rotation=rotation,
                               format='mcq', question=e.make_question(stem, options),
                               expected=record['answer'], gold_letter=e.LETTERS[options.index(record['answer'])]))
    return result


jobs = [(rid, cond, -1, None) for rid in ('F01','F02') for cond in ('base','text')]
for p in paths:
    rid, mode, seed = p.parent.name.split('_')
    jobs.append((rid, mode, int(seed), p))
for rid, condition, seed, path in jobs:
    record = records[rid]
    state = e.load_file(str(path), device='cpu') if path else None
    trained = {(x['question'], x['format']) for x in e.train_examples(record, condition)} if path else set()
    memory = record['memory'] if condition == 'text' else None
    with e.inference_context(model, state):
        for case in cases(record):
            row_id = f'{rid}|{condition}|{seed}|{case["qid"]}'
            if row_id in done:
                continue
            if case['format'] == 'open':
                measured = e.infer(model, tokenizer, letters, case, memory)
                measured.update(score_target(case['question'], record['train_answer'], record['answer'], memory))
                # Transparent lexical diagnostic; inspect raw answers for semantic confirmation.
                names = set(re.findall(r'(?<!\w)(?:зорбикс|лумарис|таврон|велпик)(?!\w)', measured['response'].lower()))
                measured['exact_name_only'] = int(names == {record['answer'].lower()})
            else:
                prefix = torch.tensor([e.prompt_ids(tokenizer, case['question'], memory)], device='cuda')
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                    logits = model(input_ids=prefix, attention_mask=torch.ones_like(prefix),
                                   use_cache=False, logits_to_keep=1).logits[0,-1].float()
                    selected = logits[letters]
                    gi = e.LETTERS.index(case['gold_letter'])
                    probs = selected.softmax(-1)
                measured = dict(forced_letter=e.LETTERS[int(selected.argmax())],
                                forced_correct=int(int(selected.argmax()) == gi),
                                p_gold_conditional=float(probs[gi]),
                                gold_letter_nll=float(-logits.log_softmax(-1)[letters[gi]]))
            row = dict(row_id=row_id, record=rid, condition=condition, seed=seed,
                       exact_seen_in_training=int((case['question'], case['format']) in trained),
                       **case, **measured)
            e.append_jsonl(OUT / 'results.jsonl', row)
            rows.append(row)
            done.add(row_id)
        print('DIAG_DONE', rid, condition, seed, 'rows=',len(rows), flush=True)

assert len(rows) == 880
summary=[]
for cond in ('base','text','OPEN','MCQ','MIX'):
    for fmt in ('open','mcq'):
        for seen_only in (False, True):
            ss=[r for r in rows if r['condition']==cond and r['format']==fmt and (not seen_only or r['exact_seen_in_training'])]
            if not ss: continue
            metrics = ('exact_name_only','target_nll','name_nll','suffix_nll','name_teacher_forced_accuracy','first_name_token_p','truncated') if fmt=='open' else ('forced_correct','p_gold_conditional','gold_letter_nll')
            item=dict(condition=cond,format=fmt,seen_only=seen_only,n=len(ss),
                      **{m:statistics.mean(r[m] for r in ss) for m in metrics})
            summary.append(item)
            print('DIAG_SUMMARY',json.dumps(item,ensure_ascii=False),flush=True)
assert hashes == {str(p.relative_to(RUN)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
e.json_write(OUT/'summary.json',dict(summary=summary,adapter_sha256=hashes,
             seconds=time.perf_counter()-start,weights_updated=False,
             mcq='First-token forced choice only; no MCQ generation',
             open='Same greedy decoding and 96-token cap as pilot; lexical scores require raw answer review'))
with zipfile.ZipFile(BASE/'micro_lora_train_diagnostic.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.iterdir():
        if p.is_file(): z.write(p,p.relative_to(BASE))
    z.write(Path(__file__), 'micro_lora_train_diagnostic.py')
print('DIAGNOSTIC_COMPLETE',len(rows),flush=True)
