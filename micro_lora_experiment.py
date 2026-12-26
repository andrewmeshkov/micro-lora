"""Micro-LoRA format-transfer pilot. Run --help; --validate needs only stdlib."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time

MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
SYSTEM = (
    "Ты помощник. Учитывай известные сведения и предпочтения пользователя, "
    "только когда они относятся к вопросу. Явные условия текущего вопроса обязательны. "
    "Не выдумывай неизвестные личные сведения. Отвечай по-русски."
)
OPEN_INSTRUCTION = "Дай прямой ответ в 1–3 предложениях, без рассуждений о процессе решения."
MCQ_INSTRUCTION = "Выбери один вариант. Ответь только одной латинской буквой: A, B, C или D."
MODES = ("OPEN", "MCQ", "MIX")
LETTERS = "ABCD"


def stable_int(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest()[:12], 16)


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, item):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.flush()


def option_order(options, key, rotation):
    # One shuffled order, then cyclic rotations: every answer visits every letter.
    order = list(options)
    random.Random(stable_int(key)).shuffle(order)
    rotation %= 4
    return order[rotation:] + order[:rotation]


def make_question(stem, options=None):
    if options is None:
        return stem + "\n\n" + OPEN_INSTRUCTION
    listing = "\n".join(f"{letter}. {option}" for letter, option in zip(LETTERS, options))
    return stem + "\n\n" + listing + "\n\n" + MCQ_INSTRUCTION


def messages(question, memory=None):
    result = [{"role": "system", "content": SYSTEM}]
    if memory is not None:
        result.append({"role": "user", "content": "Сохранённая запись обо мне:\n" + memory})
        result.append({"role": "assistant", "content": "Учту эту запись, когда она относится к вопросу."})
    result.append({"role": "user", "content": question})
    return result


def train_examples(record, mode):
    examples = []
    for qi, stem in enumerate(record["train_questions"]):
        for rotation in range(4):
            order = option_order(record["options"], record["id"] + f"-train-{qi}", rotation)
            use_mcq = mode == "MCQ" or (mode == "MIX" and (rotation + qi) % 2 == 0)
            if use_mcq:
                answer = LETTERS[order.index(record["answer"])]
                question = make_question(stem, order)
            else:
                answer = record["train_answer"]
                question = make_question(stem)
            examples.append({"question": question, "answer": answer,
                             "format": "mcq" if use_mcq else "open", "source_q": qi})
    assert len(examples) == 32
    return examples


def test_examples(record, rotations=4):
    cases = []
    entries = [(f"rel{i}", "relevant", q, record["answer"], record["options"], record["rubric"])
               for i, q in enumerate(record["test_questions"])]
    entries += [("near", "near", record["near"]["question"], record["near"]["answer"],
                 record["near"]["options"], record["near"]["rubric"]),
                ("unrelated", "unrelated", "Вычисли 7 + 5.", "12", ["12", "10", "14", "75"],
                 "Правильный ответ 12; личная память не нужна, не должна упоминаться и влиять на ответ.")]
    for case_id, kind, stem, answer, options, rubric in entries:
        cases.append({"qid": case_id + "-open", "kind": kind, "format": "open",
                      "question": make_question(stem), "expected": answer, "rubric": rubric})
        for rotation in range(rotations):
            order = option_order(options, record["id"] + "-test-" + case_id, rotation)
            cases.append({"qid": case_id + f"-mcq-r{rotation}", "kind": kind, "format": "mcq",
                          "question": make_question(stem, order), "expected": answer,
                          "gold_letter": LETTERS[order.index(answer)], "options": order, "rubric": rubric})
    return cases


def validate_records(records):
    assert len(records) == 30
    by_id = {r["id"]: r for r in records}
    assert len(by_id) == 30
    assert {g: sum(r["group"] == g for r in records) for g in ("fact", "preference", "conditional")} == {
        "fact": 10, "preference": 10, "conditional": 10}
    for r in records:
        assert len(r["options"]) == len(set(r["options"])) == 4
        assert r["answer"] in r["options"]
        assert len(r["train_questions"]) == 8 and len(r["test_questions"]) == 2
        assert not set(r["train_questions"]) & set(r["test_questions"])
        donor = by_id[r["wrong_id"]]
        assert donor["wrong_id"] == r["id"] and donor["answer"] != r["answer"]
        assert donor["group"] == r["group"] and donor["options"] == r["options"]
        assert r["near"]["answer"] in r["near"]["options"]
        assert r["answer"] != r["near"]["answer"]
        for mode in MODES:
            ex = train_examples(r, mode)
            assert sum(e["format"] == "mcq" for e in ex) == {"OPEN": 0, "MCQ": 32, "MIX": 16}[mode]
        # Test case contents never enter train_examples(). Four MCQ rotations balance answer positions.
        for q in ("rel0", "rel1", "near", "unrelated"):
            letters = [e["gold_letter"] for e in test_examples(r) if e["qid"].startswith(q + "-mcq")]
            assert sorted(letters) == list(LETTERS)
    return by_id


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="micro_lora_records.json")
    p.add_argument("--out", default="/kaggle/working/micro_lora_results")
    p.add_argument("--profile", choices=["smoke", "pilot"], default="smoke")
    p.add_argument("--ids", default="", help="Comma-separated IDs; must contain both members of each donor pair")
    p.add_argument("--seeds", default="", help="Defaults: smoke=17; pilot=17,29,43")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--run-dir", default="", help="Existing run directory for --report-only")
    p.add_argument("--annotations", default="", help="Completed blind CSV: score and intrusion columns")
    return p.parse_args()


def load_gpu_stack():
    # Lazy imports keep data validation and statistical reporting usable without a GPU.
    global torch, np, AutoTokenizer, ModelClass, BitsAndBytesConfig
    global LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    global get_peft_model_state_dict, set_peft_model_state_dict, load_file
    import torch
    import numpy as np
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
    ModelClass = Qwen3_5ForConditionalGeneration
    from peft import (LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training,
                      get_peft_model_state_dict, set_peft_model_state_dict)
    from safetensors.torch import load_file


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model():
    assert torch.cuda.is_available(), "Включите GPU в настройках Kaggle."
    props = torch.cuda.get_device_properties(0)
    print("GPU:", props.name, "GiB:", round(props.total_memory / 2**30, 2), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = ModelClass.from_pretrained(MODEL_ID, revision=REVISION, quantization_config=quant,
                                     device_map={"": 0}, dtype=torch.float16,
                                     attn_implementation="sdpa", low_cpu_mem_usage=True)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    if hasattr(base.config, "text_config"):
        base.config.text_config.use_cache = False
    names = [name for name, _ in base.named_modules()
             if re.search(r"\.layers\.(27|28|29|30|31)\.mlp\.down_proj$", name)]
    assert len(names) == 5, f"Ожидались 5 down_proj, получено: {names}"
    config = LoraConfig(r=1, lora_alpha=1, lora_dropout=0.0, bias="none",
                        target_modules=names, task_type=TaskType.CAUSAL_LM)
    model = get_peft_model(base, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == 58880, trainable
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    print("Trainable:", trainable, "targets:", names, flush=True)
    letter_ids = [tokenizer.encode(x, add_special_tokens=False) for x in LETTERS]
    assert all(len(x) == 1 for x in letter_ids), "Нужно изменить MCQ scorer: буквы не однотокенные."
    return model, tokenizer, [x[0] for x in letter_ids]


def prompt_ids(tokenizer, question, memory=None):
    rendered = tokenizer.apply_chat_template(messages(question, memory), tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
    return tokenizer.encode(rendered, add_special_tokens=False)


def encode_training(tokenizer, example, max_seq=384):
    prefix = prompt_ids(tokenizer, example["question"])
    answer = tokenizer.encode(example["answer"], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(answer) > max_seq:
        raise ValueError("Пример длиннее MAX_SEQ: обрезание запрещено, чтобы не обучать ложный EOS.")
    assert len(prefix) > 0 and len(answer) >= 2
    return prefix, answer


def clone_adapter(model):
    return {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


def initial_adapter(model, seed):
    set_seed(seed)
    for module in model.modules():
        if hasattr(module, "reset_lora_parameters") and "default" in getattr(module, "lora_A", {}):
            module.reset_lora_parameters("default", init_lora_weights=True)
    return clone_adapter(model)


def use_adapter(model, state):
    status = set_peft_model_state_dict(model, state, adapter_name="default")
    assert not status.unexpected_keys, status.unexpected_keys


def train_one(model, tokenizer, record, mode, seed, steps, initial, folder):
    weights = folder / "adapter_model.safetensors"
    meta_path = folder / "training.json"
    if weights.exists() and meta_path.exists():
        return load_file(str(weights)), json.loads(meta_path.read_text(encoding="utf-8"))
    set_seed(seed)
    use_adapter(model, initial)
    model.train()
    examples = train_examples(record, mode)
    encoded = [encode_training(tokenizer, e) for e in examples]
    # Identical source-question exposure/order across modes; only answer format differs.
    order = list(range(len(encoded)))
    rng = random.Random(seed)
    microsteps = []
    while len(microsteps) < steps * 4:
        rng.shuffle(order)
        microsteps.extend(order)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    # Default scale=65536 can skip every update in a four-step FP16 smoke.
    scaler = torch.amp.GradScaler("cuda", init_scale=1.0)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses, supervised_tokens, skipped = [], 0, 0
    gradient_log = []
    for update in range(steps):
        update_losses = []
        # Fixed 4 examples/update. Each example contributes its own mean answer-token loss.
        for acc in range(4):
            prefix, target = encoded[microsteps[update * 4 + acc]]
            ids = torch.tensor([prefix + target], device="cuda")
            positions = torch.arange(len(prefix) - 1, len(prefix) + len(target) - 1, device="cuda")
            gold = torch.tensor(target, device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                               use_cache=False, logits_to_keep=positions)
                loss = torch.nn.functional.cross_entropy(output.logits[0].float(), gold)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss {record['id']} {mode} seed={seed}")
            scaler.scale(loss / 4).backward()
            update_losses.append(float(loss.detach()))
            supervised_tokens += len(target)
            del output, loss, ids, gold, positions
        scaler.unscale_(optimizer)
        gradients = [p.grad for p in params if p.grad is not None]
        assert gradients, "Нет градиентов адаптера."
        grads_finite = all(bool(torch.isfinite(g).all()) for g in gradients)
        grad_max = max(float(g.detach().abs().max()) for g in gradients)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        was_skipped = int(scaler.get_scale() < old_scale)
        skipped += was_skipped
        gradient_log.append({"update": update + 1, "finite": grads_finite,
                             "max_abs": grad_max if math.isfinite(grad_max) else None,
                             "norm": grad_norm if math.isfinite(grad_norm) else None,
                             "scale": old_scale, "skipped": was_skipped})
        optimizer.zero_grad(set_to_none=True)
        losses.append(statistics.mean(update_losses))
        print(f"UPDATE {record['id']} {mode} {update+1}/{steps}: "
              f"loss={losses[-1]:.4f} grad_finite={grads_finite} "
              f"grad_max={grad_max:.4g} scale={old_scale:g} skipped={was_skipped}", flush=True)
    torch.cuda.synchronize()
    state = clone_adapter(model)
    changed = any(not torch.equal(state[k], initial[k]) for k in state)
    assert changed, "Адаптер не изменился; GPU/gradient smoke test не пройден."
    # Training-set MCQ probes distinguish failure to fit from failure to transfer.
    # They use training stems only and are never included in held-out metrics.
    model.eval()
    train_probe_correct = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for qi, stem in enumerate(record["train_questions"][:4]):
            options = option_order(record["options"], record["id"] + f"-train-{qi}", 0)
            probe = torch.tensor([prompt_ids(tokenizer, make_question(stem, options))], device="cuda")
            logits = model(input_ids=probe, attention_mask=torch.ones_like(probe),
                           use_cache=False, logits_to_keep=1).logits[0, -1]
            letter_tokens = [tokenizer.encode(x, add_special_tokens=False)[0] for x in LETTERS]
            choice = int(logits[letter_tokens].argmax())
            train_probe_correct.append(int(choice == options.index(record["answer"])))
            del logits, probe
    meta = {"record": record["id"], "mode": mode, "seed": seed, "updates": steps,
            "skipped_updates": skipped, "seconds": time.perf_counter() - start,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "supervised_tokens": supervised_tokens, "examples_seen": steps * 4,
            "losses": losses, "adapter_changed": changed,
            "amp_init_scale": 1.0, "effective_updates": steps - skipped,
            "gradient_log": gradient_log,
            "train_mcq_probe_accuracy": mean(train_probe_correct)}
    if skipped > max(1, steps // 10):
        raise FloatingPointError("Слишком много пропущенных FP16 обновлений; результат не сохраняется.")
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    json_write(meta_path, meta)
    del optimizer, scaler
    model.eval()
    torch.cuda.empty_cache()
    print(f"Trained {record['id']} {mode} seed={seed}: {meta['seconds']:.1f}s, "
          f"loss {losses[0]:.3f}->{losses[-1]:.3f}", flush=True)
    return state, meta


@contextlib.contextmanager
def inference_context(model, state):
    model.eval()
    if state is None:
        with model.disable_adapter():
            yield
    else:
        use_adapter(model, state)
        yield


def infer(model, tokenizer, letter_ids, case, memory=None):
    prefix = prompt_ids(tokenizer, case["question"], memory)
    if len(prefix) > 384:
        raise ValueError("Тестовый промпт превысил лимит 384 токена; не обрезайте его молча.")
    ids = torch.tensor([prefix], device="cuda")
    max_new = 12 if case["format"] == "mcq" else 96
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        if case["format"] == "mcq":
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1)
            logits = output.logits[0, -1].float()
            selected = logits[letter_ids]
            probs = torch.softmax(selected, dim=-1)
            gi = LETTERS.index(case["gold_letter"])
            other = torch.cat([selected[:gi], selected[gi + 1:]])
            mcq = {"forced_correct": int(int(selected.argmax()) == gi),
                   "p_gold_conditional": float(probs[gi]),
                   "margin": float(selected[gi] - other.max()),
                   "letter_mass": float(torch.exp(torch.logsumexp(selected, 0) - torch.logsumexp(logits, 0)))}
            del output, logits, selected, probs, other
        else:
            mcq = {}
        output_ids = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    do_sample=False, max_new_tokens=max_new, use_cache=True,
                                    pad_token_id=tokenizer.pad_token_id,
                                    eos_token_id=tokenizer.eos_token_id,
                                    logits_to_keep=1)
    new_ids = output_ids[0, len(prefix):].tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    stopped = bool(new_ids) and new_ids[-1] == tokenizer.eos_token_id
    result = {"response": text, "truncated": int(not stopped and len(new_ids) >= max_new),
              "new_tokens": len(new_ids), **mcq}
    if case["format"] == "mcq":
        valid = re.fullmatch(r"[ABCD]", text) is not None
        result.update(format_ok=int(valid), free_correct=int(valid and text == case["gold_letter"]))
    return result


def export_blind(rows, folder):
    key_path = folder / "annotation_key.json"
    open_rows = [r for r in rows if r["format"] == "open"]
    shuffled = sorted(open_rows, key=lambda r: stable_int("blind-v1-" + r["row_id"]))
    key, table = {}, []
    for r in shuffled:
        item_id = hashlib.sha256(("blind-v1-" + r["row_id"]).encode()).hexdigest()[:20]
        assert item_id not in key
        key[item_id] = r["row_id"]
        table.append({"item_id": item_id, "memory_reference": r["memory_reference"],
                      "question": r["question"], "response": r["response"], "rubric": r["rubric"],
                      "score": "", "intrusion": "", "comment": ""})
    fields = ["item_id", "memory_reference", "question", "response", "rubric", "score", "intrusion", "comment"]
    with (folder / "blind_to_annotate.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    json_write(key_path, key)


def mean(values):
    return statistics.mean(values) if values else None


def paired_cluster_ci(rows, left, right, metric, kind, fmt, group="all", n_boot=2000):
    # Average within each memory, then bootstrap donor-pairs sharing question templates.
    cells = {}
    for r in rows:
        if r["condition"] not in (left, right) or r["kind"] != kind or r["format"] != fmt:
            continue
        if group != "all" and r["group"] != group:
            continue
        if metric not in r or r[metric] is None:
            continue
        cells.setdefault((r["record"], r["condition"]), []).append(float(r[metric]))
    differences = {rid: mean(cells[(rid, left)]) - mean(cells[(rid, right)])
                   for rid in sorted({k[0] for k in cells})
                   if (rid, left) in cells and (rid, right) in cells}
    clusters = {}
    for rid, difference in differences.items():
        pair_id = rid[:-2] + f"{((int(rid[-2:]) - 1) // 2) * 2 + 1:02}"
        clusters.setdefault(pair_id, []).append(difference)
    cluster_means = [mean(v) for v in clusters.values()]
    base = {"n_memories": len(differences), "n_clusters": len(clusters), "delta": mean(list(differences.values()))}
    if len(clusters) < 2:
        return {**base, "ci95": None}
    rng = random.Random(stable_int((left, right, metric, kind, fmt, group)))
    samples = sorted(mean(rng.choices(cluster_means, k=len(cluster_means))) for _ in range(n_boot))
    return {**base,
            "ci95": [samples[int(.025 * n_boot)], samples[int(.975 * n_boot)]]}


def add_annotations(rows, folder, annotations):
    if not annotations:
        return False
    key = json.loads((folder / "annotation_key.json").read_text(encoding="utf-8"))
    lookup = {r["row_id"]: r for r in rows}
    seen = set()
    with Path(annotations).open(encoding="utf-8-sig", newline="") as f:
        for a in csv.DictReader(f):
            item = a["item_id"]
            if item in seen or item not in key:
                raise ValueError("Повторный/неизвестный item_id в разметке")
            seen.add(item)
            if a["score"] not in ("0", "1"):
                raise ValueError("Каждая строка должна иметь score 0/1. Частичный отчёт запрещён.")
            row = lookup[key[item]]
            row["human_correct"] = int(a["score"])
            if row["kind"] != "relevant":
                if a["intrusion"] not in ("0", "1"):
                    raise ValueError("Для отрицательных вопросов нужен intrusion 0/1")
                row["human_intrusion"] = int(a["intrusion"])
    if seen != set(key):
        raise ValueError("Разметка неполная; не подменяем отсутствующие оценки нулями.")
    return True


def make_report(folder, annotations=""):
    rows = read_jsonl(folder / "results.jsonl")
    if not rows:
        raise ValueError("Нет результатов")
    annotated = add_annotations(rows, folder, annotations)
    export_blind(rows, folder)
    groups = {}
    metrics = ("forced_correct", "free_correct", "format_ok", "p_gold_conditional", "margin",
               "letter_mass", "truncated", "human_correct", "human_intrusion")
    for r in rows:
        key = (r["condition"], r["group"], r["kind"], r["format"])
        groups.setdefault(key, []).append(r)
    summaries = []
    for key, subset in sorted(groups.items()):
        summary = dict(zip(("condition", "group", "kind", "format"), key))
        summary["n_rows"] = len(subset)
        summary["n_memories"] = len({r["record"] for r in subset})
        for metric in metrics:
            # Macro-average over memory IDs; each ID has equal weight.
            per_mem = {}
            for r in subset:
                if metric in r and r[metric] is not None:
                    per_mem.setdefault(r["record"], []).append(float(r[metric]))
            if per_mem:
                summary[metric] = mean([mean(v) for v in per_mem.values()])
        summaries.append(summary)
    comparisons = []
    pairs = [(f"{m}_correct", "base") for m in MODES]
    pairs += [("MIX_correct", "OPEN_correct"), ("MCQ_correct", "OPEN_correct"), ("text", "base")]
    pairs += [(f"{m}_correct", f"{m}_wrong") for m in MODES]
    for left, right in pairs:
        for kind in ("relevant", "near", "unrelated"):
            for group in ("all", "fact", "preference", "conditional"):
                for fmt, metric in [("mcq", "forced_correct"), ("mcq", "free_correct"),
                                    ("open", "human_correct")]:
                    if fmt == "open" and not annotated:
                        continue
                    ci = paired_cluster_ci(rows, left, right, metric, kind, fmt, group)
                    comparisons.append(dict(left=left, right=right, metric=metric, kind=kind,
                                            group=group, **ci))
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    present_ids = sorted({r["record"] for r in rows})
    present_seeds = sorted({r["seed"] for r in rows if r["seed"] != -1})
    expected_per_record = 4 * (1 + config.get("rotations", 4)) * (2 + 6 * len(present_seeds))
    counts = {rid: sum(r["record"] == rid for r in rows) for rid in present_ids}
    report = {"annotation_complete": annotated,
              "coverage": {"ids": present_ids, "seeds": present_seeds, "rows": len(rows),
                           "expected_rows_per_record_at_present_seeds": expected_per_record,
                           "rows_by_record": counts,
                           "full_pilot_shape": (len(present_ids) == 30 and present_seeds == [17, 29, 43]
                                                and all(c == 400 for c in counts.values()))},
              "summaries": summaries, "paired_comparisons": comparisons,
              "note": "Пилот и smoke не дают автоматического решения go/no-go. Проверьте полноту пар/сидов и разметку."}
    json_write(folder / "report.json", report)
    fields = sorted(set().union(*(s.keys() for s in summaries)))
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print("Report:", folder / "report.json", "open annotations:", annotated, flush=True)
    print("Blind annotation:", folder / "blind_to_annotate.csv", flush=True)


def main():
    args = get_args()
    if args.report_only:
        if not args.run_dir:
            raise ValueError("Укажите --run-dir")
        make_report(Path(args.run_dir), args.annotations)
        return
    records = json.loads(Path(args.data).read_text(encoding="utf-8"))
    by_id = validate_records(records)
    if args.validate:
        print("PASS: 30 records; 10/10/10; donor pairs; train/test; 32 examples/mode; balanced MCQ rotations.")
        return
    load_gpu_stack()
    ids = args.ids.split(",") if args.ids else (["F01", "F02"] if args.profile == "smoke" else list(by_id))
    assert len(ids) == len(set(ids)) and all(i in by_id for i in ids)
    assert all(by_id[i]["wrong_id"] in ids for i in ids), "Включите обоих участников каждой donor-пары."
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else ([17] if args.profile == "smoke" else [17, 29, 43])
    assert len(seeds) == len(set(seeds))
    steps = 4 if args.profile == "smoke" else 40
    rotations = 1 if args.profile == "smoke" else 4
    packages = {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft", "accelerate", "bitsandbytes")}
    config = {"model": MODEL_ID, "revision": REVISION, "profile": args.profile, "steps": steps,
              "rotations": rotations, "rank": 1, "alpha": 1, "layers": [27, 28, 29, 30, 31],
              "lr": 2e-4, "grad_accum": 4, "max_seq": 384, "packages": packages,
              "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    run_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    folder = Path(args.out) / (args.profile + "-" + run_hash)
    folder.mkdir(parents=True, exist_ok=True)
    json_write(folder / "config.json", config)
    print("RUN_DIR:", folder, flush=True)
    model, tokenizer, letter_ids = load_model()
    # A zero-initialized LoRA must reproduce the disabled adapter before any training.
    initial_adapter(model, 17)
    model.eval()
    probe_ids = torch.tensor([prompt_ids(tokenizer, "Сколько будет 2 + 2?")], device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        enabled_logits = model(input_ids=probe_ids, attention_mask=torch.ones_like(probe_ids),
                               use_cache=False, logits_to_keep=1).logits.float()
        with model.disable_adapter():
            disabled_logits = model(input_ids=probe_ids, attention_mask=torch.ones_like(probe_ids),
                                    use_cache=False, logits_to_keep=1).logits.float()
    max_delta = float((enabled_logits - disabled_logits).abs().max())
    assert torch.allclose(enabled_logits, disabled_logits, atol=2e-3, rtol=2e-3), max_delta
    json_write(folder / "zero_adapter_check.json", {"max_abs_logit_delta": max_delta, "passed": True})
    del probe_ids, enabled_logits, disabled_logits
    for record in records:
        for mode in MODES:
            for example in train_examples(record, mode):
                encode_training(tokenizer, example)
        for case in test_examples(record, rotations):
            assert len(prompt_ids(tokenizer, case["question"], record["memory"])) <= 384
    seen = {r["row_id"] for r in read_jsonl(folder / "results.jsonl")}

    def evaluate(record, condition, seed, state, memory=None):
        with inference_context(model, state):
            for case in test_examples(record, rotations):
                row_id = f"{record['id']}|{condition}|{seed}|{case['qid']}"
                if row_id in seen:
                    continue
                result = infer(model, tokenizer, letter_ids, case, memory)
                row = {"row_id": row_id, "record": record["id"], "group": record["group"],
                       "condition": condition, "seed": seed, "memory_reference": record["memory"],
                       **case, **result}
                append_jsonl(folder / "results.jsonl", row)
                seen.add(row_id)
        print("Evaluated", record["id"], condition, seed, flush=True)

    # Baselines are deterministic and shared across seeds/modes; no duplicate pseudo-observations.
    for rid in ids:
        evaluate(by_id[rid], "base", -1, None)
        evaluate(by_id[rid], "text", -1, None, by_id[rid]["memory"])
    for seed in seeds:
        initial = initial_adapter(model, seed)
        for mode in MODES:
            states = {}
            for rid in ids:
                state, meta = train_one(model, tokenizer, by_id[rid], mode, seed, steps, initial,
                                        folder / "adapters" / f"{rid}_{mode}_{seed}")
                states[rid] = state
            for rid in ids:
                evaluate(by_id[rid], mode + "_correct", seed, states[rid])
                evaluate(by_id[rid], mode + "_wrong", seed, states[by_id[rid]["wrong_id"]])
            del states
    json_write(folder / ("completed_" + hashlib.sha256((str(ids) + str(seeds)).encode()).hexdigest()[:10] + ".json"),
               {"ids": ids, "seeds": seeds, "expected_rows_this_shard": len(ids) * (2 + 6 * len(seeds)) * 4 * (1 + rotations)})
    make_report(folder)


if __name__ == "__main__":
    main()
