#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Independent baselines for the PCE ACL revision.

Direct1/CoT1 are single-call methods and never consume a candidate pool.
SC8, BoN8 and Beam4 each run their own generation procedure; no candidates
are reused across methods.
"""
import argparse
import json
import math
import os
import re
import sys
import shutil
from types import SimpleNamespace
import time
from collections import Counter
from pathlib import Path

EXPECTED = {
    "gsm8k": 1319,
    "svamp": 300,
    "asdiv": 2249,
    "math500": 500,
    "mathqa": 500,
    "bbh_logical5": 100,
    "bbh_formal": 100,
}
DATA_PATHS = {
    "gsm8k": [
        "data/processed/unified/gsm8k/test.jsonl",
        "data/processed/unified/model_ablation/gsm8k_scope.jsonl",
    ],
    "svamp": [
        "data/processed/unified/svamp/test.jsonl",
        "data/processed/unified/model_ablation/svamp_scope.jsonl",
    ],
    "asdiv": [
        "data/processed/unified/asdiv/test_numeric_full.jsonl",
        "data/processed/unified/asdiv/test_numeric_full2305.jsonl",
        "data/processed/unified/asdiv/test.jsonl",
        "data/processed/unified/model_ablation/asdiv_scope.jsonl",
    ],
    "math500": [
        "data/processed/unified/math500/test.jsonl",
        "data/processed/unified/model_ablation/math500_scope.jsonl",
    ],
    "mathqa": [
        "data/processed/unified/mathqa/test.jsonl",
        "data/processed/unified/model_ablation/mathqa_scope.jsonl",
    ],
    "bbh_logical5": ["data/processed/unified/bbh_logic/logical_deduction_five_objects.jsonl"],
    "bbh_formal": ["data/processed/unified/bbh_logic/formal_fallacies.jsonl"],
}

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_jsonl(path, rows, mode="a"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def first_value(row, keys, default=""):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return value
    return default

def sample_id(row, index):
    return str(first_value(row, ["sample_id", "id", "qid", "question_id", "problem_id"], f"sample_{index}"))

def get_question(row):
    return str(first_value(row, ["question", "problem", "Problem", "Question", "input", "prompt"]))

def get_context(row):
    return str(first_value(row, ["context", "options", "Choices", "choices"]))

def get_gold(row, dataset):
    if dataset == "mathqa":
        return str(first_value(row, ["gold_answer", "correct", "answer", "Answer"]))
    return str(first_value(row, ["gold_answer", "answer", "Answer", "target"]))

def numeric_value(text):
    s = str(text or "").replace(",", "").replace("$", "").strip()
    if "####" in s:
        s = s.split("####")[-1].strip()
    vals = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", s)
    if not vals:
        return ""
    value = vals[-1]
    if "/" in value:
        try:
            a, b = value.split("/", 1)
            return str(round(float(a) / float(b), 10)).rstrip("0").rstrip(".")
        except Exception:
            pass
    try:
        x = float(value)
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.10f}".rstrip("0").rstrip(".")
    except Exception:
        return value

def choice_value(text):
    s = str(text or "").strip().lower()
    m = re.search(r"(?:final answer|answer)\s*[:：]\s*[\(\[]?([abcde])", s, re.I)
    if not m:
        m = re.search(r"\b([abcde])\b", s)
    return m.group(1).lower() if m else s[:1]

def strip_math(text):
    s = str(text or "").strip().lower()
    s = re.sub(r"\\boxed\s*\{", "", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("$", "").replace("\\,", "").replace("\\!", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\s+", "", s)
    return s.strip(" .;")

def extract_boxed(text):
    s = str(text or "")
    pos = s.rfind(r"\boxed")
    if pos >= 0:
        start = s.find("{", pos)
        if start >= 0:
            depth = 0
            for i in range(start, len(s)):
                if s[i] == "{":
                    depth += 1
                elif s[i] == "}":
                    depth -= 1
                    if depth == 0:
                        return s[start + 1:i].strip()
    return ""

def extract_answer(text, dataset):
    s = str(text or "").strip()
    boxed = extract_boxed(s)
    if dataset == "math500" and boxed:
        return boxed
    patterns = [
        r"Final Answer\s*[:：]\s*([^\n]+)",
        r"Therefore,\s*the final answer is\s*[:：]?\s*([^\n]+)",
        r"The answer is\s*[:：]?\s*([^\n]+)",
        r"Answer\s*[:：]\s*([^\n]+)",
        r"####\s*([^\n]+)",
    ]
    for pattern in patterns:
        found = re.findall(pattern, s, flags=re.I)
        if found:
            ans = found[-1].strip().splitlines()[0].strip()
            return ans
    lines = [x.strip() for x in s.splitlines() if x.strip()]
    return lines[-1] if lines else ""

def normalize_answer(value, dataset):
    if dataset == "mathqa":
        return choice_value(value)
    if dataset == "math500":
        return strip_math(value)
    if dataset.startswith("bbh_"):
        return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()
    return numeric_value(value)

def is_correct(pred, gold, dataset):
    if dataset == "math500":
        try:
            from math_verify import parse, verify
            return bool(verify(parse(str(gold)), parse(str(pred))))
        except Exception:
            return normalize_answer(pred, dataset) == normalize_answer(gold, dataset)
    return normalize_answer(pred, dataset) == normalize_answer(gold, dataset)

def load_dataset_rows(dataset):
    candidates = [Path(x) for x in DATA_PATHS[dataset]]
    source = next((p for p in candidates if p.exists()), None)
    if source is None:
        raise FileNotFoundError(
            f"{dataset}: no prepared JSONL found. Expected one of: "
            + ", ".join(str(x) for x in candidates)
        )
    rows = read_jsonl(source)
    normalized = []
    for i, row in enumerate(rows):
        q = get_question(row)
        gold = get_gold(row, dataset)
        if dataset == "asdiv":
            gold_num = numeric_value(gold)
            if not gold_num:
                continue
            gold = gold_num
            if not q:
                body = str(row.get("body", ""))
                q = (body + " " + str(row.get("question", ""))).strip()
        if dataset == "mathqa":
            q = str(first_value(row, ["question", "Problem", "problem"]))
        if dataset == "math500":
            q = str(first_value(row, ["question", "problem", "Problem"]))
        if not q or not gold:
            continue
        normalized.append({
            "sample_id": sample_id(row, i),
            "question": q,
            "context": get_context(row),
            "gold_answer": str(gold),
        })
    if dataset == "mathqa":
        normalized = normalized[:500]
    if len(normalized) != EXPECTED[dataset]:
        raise RuntimeError(
            f"{dataset}: expected {EXPECTED[dataset]} samples, found {len(normalized)} "
            f"from {source}; do not silently run a partial/mismatched benchmark."
        )
    print(f"[DATA] {dataset}: {len(normalized)} rows from {source}")
    return normalized

def build_prompt(row, dataset, method):
    q = row["question"]
    ctx = row.get("context", "")
    task = q
    if ctx:
        task += "\nOptions:\n" + ctx
    if dataset == "mathqa":
        answer_format = "one option letter (a, b, c, d, or e)"
    elif dataset == "math500":
        answer_format = r"the final mathematical expression inside \boxed{...}"
    elif dataset.startswith("bbh_"):
        answer_format = "the exact short answer required by the task"
    else:
        answer_format = "the final numeric answer"
    if method == "direct1":
        instruction = (
            "Solve the problem directly. Do not provide chain-of-thought or intermediate steps. "
            f"Return only the {answer_format}, on one line as Final Answer: <answer>."
        )
    else:
        instruction = (
            "Solve the problem carefully step by step and check the result. "
            f"The last line must be Final Answer: <answer>, containing {answer_format}."
        )
        if dataset == "math500":
            instruction += r" Put the final expression in \boxed{...}."
    return f"{instruction}\n\nProblem:\n{task}\n\nSolution:\n"

def verify_prompt(question, candidate_text, answer):
    return (
        "You are verifying a reasoning path.\n\n"
        f"Problem:\n{question}\n\n"
        f"Candidate reasoning:\n{candidate_text[-6000:]}\n\n"
        f"Candidate final answer:\n{answer}\n\n"
        "Is the candidate final answer correct for the problem? "
        "Answer with exactly one token: 1 for correct, 0 for incorrect.\nAnswer:"
    )

def ptrue_from_output(output):
    text = ""
    try:
        text = output.outputs[0].text.strip()
    except Exception:
        pass
    lp1 = lp0 = None
    try:
        logprobs = output.outputs[0].logprobs[0]
    except Exception:
        logprobs = None
    if isinstance(logprobs, dict):
        for key, obj in logprobs.items():
            token = getattr(obj, "decoded_token", None) or getattr(obj, "token", None) or str(key)
            lp = getattr(obj, "logprob", None)
            if lp is None and isinstance(obj, dict):
                lp = obj.get("logprob")
            if lp is None:
                continue
            token = str(token).replace("▁", " ").strip()
            if token == "1":
                lp1 = float(lp) if lp1 is None else max(lp1, float(lp))
            elif token == "0":
                lp0 = float(lp) if lp0 is None else max(lp0, float(lp))
    if lp1 is not None and lp0 is not None:
        m = max(lp1, lp0)
        a, b = math.exp(lp1 - m), math.exp(lp0 - m)
        return a / max(a + b, 1e-12), "logprob_1_vs_0", text
    if text.startswith("1"):
        return 0.9, "fallback_generated_1", text
    if text.startswith("0"):
        return 0.1, "fallback_generated_0", text
    return 0.5, "fallback_unknown", text

def majority_answer(answers, dataset):
    normed = [normalize_answer(x, dataset) for x in answers]
    normed = [x for x in normed if x]
    if not normed:
        return ""
    counts = Counter(normed)
    first = {}
    for i, value in enumerate(normed):
        first.setdefault(value, i)
    return sorted(counts, key=lambda x: (-counts[x], first[x]))[0]

def output_path(model_tag, dataset, method):
    return Path("outputs/predictions/independent_baselines_v2") / model_tag / f"{dataset}_{method}.jsonl"

def metric_path(model_tag, dataset, method):
    return Path("outputs/metrics/independent_baselines_v2") / model_tag / f"{dataset}_{method}.json"

def beam_outputs(llm, prompts, params, cap):
    """vLLM's dedicated beam API returns prompt-prefixed sequences in rank order."""
    tok = llm.get_tokenizer()
    encoded = [list(tok.encode(p)) for p in prompts]
    replies = llm.beam_search([{"prompt_token_ids": ids.copy()} for ids in encoded], params)
    if len(replies) != len(encoded):
        raise RuntimeError("Beam batch size mismatch")
    requests = []
    for ids, reply in zip(encoded, replies):
        if not reply.sequences:
            raise RuntimeError("Empty beam output")
        seq = reply.sequences[0]
        if list(seq.tokens[:len(ids)]) != ids:
            raise RuntimeError("Unexpected beam prompt prefix")
        generated = list(seq.tokens[len(ids):])
        eos = getattr(tok, "eos_token_id", None)
        finished = getattr(seq, "finish_reason", None)
        if not finished:
            finished = "length" if len(generated) >= cap and generated[-1] != eos else "stop"
        best = SimpleNamespace(text=tok.decode(generated, skip_special_tokens=True),
                               token_ids=generated, finish_reason=finished,
                               cumulative_logprob=getattr(seq, "cum_logprob", None))
        requests.append(SimpleNamespace(prompt_token_ids=ids, outputs=[best]))
    return requests


def validate_row(r, source, tag, ds, method):
    qid = r["sample_id"]
    if (r["model"], r["dataset"], r["method"]) != (tag, ds, method) or qid not in source:
        raise ValueError(f"Unexpected identity at {qid}")
    if any(r[k] != source[qid][k] for k in ("question", "gold_answer")):
        raise ValueError(f"Question or gold mismatch at {qid}")
    width = 8 if method in ("sc8", "bon8") else 1
    cands = r["candidates"]
    if (not isinstance(r["correct"], bool) or not isinstance(r["normalized_prediction"], str)
            or len(cands) != width or len(r.get("p_true", [])) != (8 if method == "bon8" else 0)):
        raise ValueError(f"Incomplete prediction at {qid}")
    for c in cands:
        if not isinstance(c["text"], str) or c["tokens"] < 0 or not c.get("finish_reason"):
            raise ValueError(f"Missing completion at {qid}")
    if sum(c["tokens"] for c in cands) + r.get("verifier_generated_tokens", 0) != r["total_generated_tokens"]:
        raise ValueError(f"Token mismatch at {qid}")
    if r["elapsed_seconds"] < 0 or not math.isfinite(r["elapsed_seconds"]):
        raise ValueError(f"Invalid timing at {qid}")


def compact_row(row):
    # All raw text stays in the original JSONL. Retain only scoring data in memory.
    reduced = {k:v for k,v in row.items() if k not in ("question", "prediction", "gold_answer", "candidates")}
    reduced["candidates"] = [{k:c.get(k) for k in ("tokens","finish_reason","normalized_answer")}
                             for c in row["candidates"]]
    return reduced


def scan_predictions(rows, tag, ds, method, repair=False):
    source = {r["sample_id"]: r for r in rows}
    if len(source) != len(rows):
        raise ValueError(f"Duplicate source IDs: {ds}")
    path = output_path(tag, ds, method)
    saved = {}
    if not path.exists():
        return saved
    with path.open("rb") as stream:
        while True:
            pos = stream.tell()
            line = stream.readline()
            if not line:
                break
            try:
                r = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not repair or line.endswith(b"\n") or stream.read(1):
                    raise
                # Only an interrupted, non-JSON trailing fragment is recoverable.
                # Keep the entire original, including the fragment, before replacing.
                backup = path.with_name(path.name + f".interrupted-{time.time_ns()}.bak")
                shutil.copy2(path, backup)
                tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
                shutil.copyfile(backup, tmp)
                with tmp.open("r+b") as dest:
                    dest.truncate(pos)
                tmp.replace(path)
                print("[RECOVERED TAIL] saved original", backup, flush=True)
                break
            validate_row(r, source, tag, ds, method)
            qid = r["sample_id"]
            if qid in saved:
                raise ValueError(f"Duplicate prediction at {qid}")
            saved[qid] = compact_row(r)
            if repair and not line.endswith(b"\n"):
                with path.open("ab") as f:
                    f.write(b"\n")
    return saved


def run_method(llm, rows, dataset, model_tag, method, batch_direct=16, *, cache=None):
    from vllm import SamplingParams

    out_fp = output_path(model_tag, dataset, method)
    out_fp.parent.mkdir(parents=True, exist_ok=True)
    matrix = cache is not None
    if not matrix:
        cache = scan_predictions(rows, model_tag, dataset, method)
    source = {r["sample_id"]:r for r in rows}
    pending = [r for r in rows if r["sample_id"] not in cache]
    prior = len(rows) - len(pending)
    native_beam = method == "beam4" and callable(getattr(llm, "beam_search", None))
    if not pending:
        print(f"[SKIP COMPLETE] {model_tag}/{dataset}/{method}")
    else:
        print(f"[RUN] {model_tag}/{dataset}/{method}: pending={len(pending)}")
        max_tokens = 512 if method == "direct1" else (3072 if dataset == "math500" and method in {"cot1", "beam4"} else 2048)
        if method == "sc8":
            params = SamplingParams(n=8, temperature=0.7, top_p=0.95, max_tokens=2048, seed=42)
            chunk_size = 1
        elif method == "bon8":
            params = SamplingParams(n=8, temperature=0.7, top_p=0.95, max_tokens=2048, seed=142)
            chunk_size = 1
        elif method == "beam4":
            if native_beam:
                from vllm.sampling_params import BeamSearchParams
                params = BeamSearchParams(beam_width=4, max_tokens=max_tokens, temperature=0.0)
            else:
                params = SamplingParams(n=1, best_of=4, use_beam_search=True, temperature=0.0,
                                        top_p=1.0, max_tokens=max_tokens)
            chunk_size = 1
        else:
            params = SamplingParams(n=1, temperature=0.2, top_p=0.9, max_tokens=max_tokens, seed=42)
            chunk_size = batch_direct
        for start in range(0, len(pending), chunk_size):
            batch = pending[start:start + chunk_size]
            prompts = [build_prompt(r, dataset, "direct1" if method == "direct1" else "cot") for r in batch]
            generation_started = time.perf_counter()
            generated = (beam_outputs(llm, prompts, params, max_tokens) if native_beam
                         else llm.generate(prompts, params, use_tqdm=False))
            if len(generated) != len(batch):
                raise RuntimeError("Missing generation request")
            generation_elapsed = time.perf_counter() - generation_started
            records = []
            for row, request_output in zip(batch, generated):
                candidates = []
                for cand in request_output.outputs:
                    txt = cand.text
                    ans = extract_answer(txt, dataset)
                    candidates.append({
                        "text": txt,
                        "answer": ans,
                        "normalized_answer": normalize_answer(ans, dataset),
                        "tokens": len(getattr(cand, "token_ids", []) or []),
                        "finish_reason": getattr(cand, "finish_reason", "unknown"),
                        "cumulative_logprob": getattr(cand, "cumulative_logprob", None),
                    })
                ptrue_values = []
                ptrue_sources = []
                verifier_elapsed = 0.0
                verifier_prompt_tokens = 0
                verifier_generated_tokens = 0
                if method == "bon8":
                    vprompts = [verify_prompt(row["question"], c["text"], c["answer"]) for c in candidates]
                    vparams = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
                    verifier_started = time.perf_counter()
                    verdicts = llm.generate(vprompts, vparams, use_tqdm=False)
                    if len(verdicts) != 8:
                        raise RuntimeError("Incomplete BoN8 verification")
                    verifier_elapsed = time.perf_counter() - verifier_started
                    for verdict in verdicts:
                        p, score_source, _ = ptrue_from_output(verdict)
                        ptrue_values.append(p)
                        ptrue_sources.append(score_source)
                        verifier_prompt_tokens += len(getattr(verdict, "prompt_token_ids", []) or [])
                        if getattr(verdict, "outputs", None):
                            verifier_generated_tokens += len(getattr(verdict.outputs[0], "token_ids", []) or [])
                    if ptrue_values:
                        chosen = max(range(len(candidates)), key=lambda i: (ptrue_values[i], candidates[i]["cumulative_logprob"] or -1e9))
                    else:
                        chosen = 0
                    prediction = candidates[chosen]["answer"]
                elif method == "sc8":
                    chosen_norm = majority_answer([c["answer"] for c in candidates], dataset)
                    chosen = next((i for i, c in enumerate(candidates) if c["normalized_answer"] == chosen_norm), 0)
                    prediction = chosen_norm
                else:
                    chosen = 0
                    prediction = candidates[0]["answer"] if candidates else ""
                gold = row["gold_answer"]
                record = {
                    "sample_id": row["sample_id"],
                    "dataset": dataset,
                    "model": model_tag,
                    "method": method,
                    "question": row["question"],
                    "gold_answer": gold,
                    "prediction": prediction,
                    "normalized_prediction": normalize_answer(prediction, dataset),
                    "correct": bool(is_correct(prediction, gold, dataset)),
                    "candidate_count": len(candidates),
                    "selected_candidate": chosen,
                    "candidates": candidates,
                    "p_true": ptrue_values,
                    "ptrue_source": ptrue_sources,
                    "prompt_tokens": len(getattr(request_output, "prompt_token_ids", []) or []),
                    "verifier_prompt_tokens": verifier_prompt_tokens,
                    "generated_tokens": sum(int(x.get("tokens", 0)) for x in candidates),
                    "verifier_generated_tokens": verifier_generated_tokens,
                    "total_generated_tokens": sum(int(x.get("tokens", 0)) for x in candidates) + verifier_generated_tokens,
                    "generation_completions": len(candidates),
                    "verifier_completions": len(ptrue_values),
                    "logical_model_completions": len(candidates) + len(ptrue_values),
                    "llm_stage_calls": 1 + int(method == "bon8"),
                    "generation_elapsed_seconds": generation_elapsed / max(len(batch), 1),
                    "verifier_elapsed_seconds": verifier_elapsed / max(len(batch), 1),
                    "elapsed_seconds": (generation_elapsed + verifier_elapsed) / max(len(batch), 1),
                }
                record.update(seed=142 if method=="bon8" else None if method=="beam4" else 42,
                              max_tokens=max_tokens, batch_questions=len(batch),
                              temperature=.7 if method in ("sc8","bon8") else 0. if method=="beam4" else .2,
                              top_p=1. if method=="beam4" else .95 if method in ("sc8","bon8") else .9)
                if method == "beam4":
                    record.update(beam_width=4, beam_api="beam_search" if native_beam else "sampling_params")
                validate_row(record, source, model_tag, dataset, method)
                records.append(record)
            write_jsonl(out_fp, records, mode="a")
            for r in records:
                cache[r["sample_id"]] = compact_row(r)
            print(f"[PROGRESS] {model_tag}/{dataset}/{method} stage={prior+start+len(batch)}/{len(rows)} saved={len(cache)}/{EXPECTED[dataset]}",flush=True)
    if not matrix:
        finish_cell(list(cache.values()), rows, dataset, model_tag, method)


def cell_metrics(results, rows, dataset, model_tag, method):
    expected_ids = {str(r["sample_id"]) for r in rows}
    result_ids = [str(r.get("sample_id", "")) for r in results]
    if len(results) != len(rows) or len(set(result_ids)) != len(rows) or set(result_ids) != expected_ids:
        raise RuntimeError(
            f"{model_tag}/{dataset}/{method}: incomplete/duplicate output "
            f"rows={len(results)} unique_ids={len(set(result_ids))} expected={len(rows)}; "
            "partial metrics were not written"
        )

    total = len(results)
    correct = sum(bool(r.get("correct")) for r in results)
    token_counts = []
    finish_reasons = Counter()
    truncated = 0
    truncated_questions = 0
    parse_failures = 0
    for r in results:
        row_truncated = False
        for cand in r.get("candidates", []):
            token_counts.append(int(cand.get("tokens", 0)))
            reason = str(cand.get("finish_reason") or "unknown")
            finish_reasons[reason] += 1
            if reason == "length":
                truncated += 1
                row_truncated = True
            if not str(cand.get("normalized_answer") or "").strip():
                parse_failures += 1
        truncated_questions += int(row_truncated)

    total_generation_prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in results)
    total_verifier_prompt_tokens = sum(int(r.get("verifier_prompt_tokens", 0)) for r in results)
    total_prompt_tokens = total_generation_prompt_tokens + total_verifier_prompt_tokens
    total_generated_tokens = sum(
        int(r.get("total_generated_tokens", sum(int(x.get("tokens", 0)) for x in r.get("candidates", []))))
        for r in results
    )
    total_verifier_tokens = sum(int(r.get("verifier_generated_tokens", 0)) for r in results)
    total_candidate_completions = sum(int(r.get("generation_completions", r.get("candidate_count", 0))) for r in results)
    total_verifier_completions = sum(int(r.get("verifier_completions", len(r.get("p_true", [])))) for r in results)
    total_model_completions = sum(int(r.get("logical_model_completions", r.get("candidate_count", 0) + len(r.get("p_true", [])))) for r in results)
    total_llm_stage_calls = sum(int(r.get("llm_stage_calls", 1 + int(bool(r.get("p_true"))))) for r in results)
    total_elapsed_seconds = sum(float(r.get("elapsed_seconds", 0.0)) for r in results)
    per_question_latency = sorted(float(r.get("elapsed_seconds", 0.0)) for r in results)

    def percentile(sorted_values, p):
        if not sorted_values:
            return 0.0
        index = max(0, min(len(sorted_values) - 1, math.ceil(p * len(sorted_values)) - 1))
        return sorted_values[index]

    summary = {
        "model": model_tag,
        "dataset": dataset,
        "method": method,
        "questions": total,
        "expected_questions": len(rows),
        "correct": correct,
        "accuracy": correct / max(total, 1),
        "total_generation_prompt_tokens": total_generation_prompt_tokens,
        "total_verifier_prompt_tokens": total_verifier_prompt_tokens,
        "total_prompt_tokens": total_prompt_tokens,
        "total_generated_tokens": total_generated_tokens,
        "total_verifier_generated_tokens": total_verifier_tokens,
        "total_tokens": total_prompt_tokens + total_generated_tokens,
        "avg_prompt_tokens_per_question": total_prompt_tokens / max(total, 1),
        "avg_total_generated_tokens_per_question": total_generated_tokens / max(total, 1),
        "avg_total_tokens_per_question": (total_prompt_tokens + total_generated_tokens) / max(total, 1),
        "total_candidate_completions": total_candidate_completions,
        "total_verifier_completions": total_verifier_completions,
        "total_model_completions": total_model_completions,
        "avg_model_completions_per_question": total_model_completions / max(total, 1),
        "total_llm_stage_calls": total_llm_stage_calls,
        "avg_llm_stage_calls_per_question": total_llm_stage_calls / max(total, 1),
        "total_elapsed_seconds": total_elapsed_seconds,
        "avg_elapsed_seconds_per_question": total_elapsed_seconds / max(total, 1),
        "p50_batch_amortized_seconds_per_question": percentile(per_question_latency, 0.50),
        "p95_batch_amortized_seconds_per_question": percentile(per_question_latency, 0.95),
        "avg_output_tokens": sum(token_counts) / max(len(token_counts), 1),
        "avg_output_tokens_per_candidate": sum(token_counts) / max(len(token_counts), 1),
        "truncated_count": truncated,
        "truncation_rate": truncated / max(len(token_counts), 1),
        "truncated_questions": truncated_questions,
        "truncated_question_rate": truncated_questions / max(total, 1),
        "answer_parse_failures": parse_failures,
        "answer_parse_failure_rate": parse_failures / max(len(token_counts), 1),
        "finish_reason_counts": dict(finish_reasons),
        "candidate_count_per_question": 8 if method in {"sc8", "bon8"} else (4 if method == "beam4" else 1),
        "returned_outputs_per_question": sum(int(r.get("candidate_count", 0)) for r in results) / max(total, 1),
    }
    summary["verifier_score_sources"] = dict(Counter(x for r in results for x in r.get("ptrue_source", [])))
    summary["total_verifier_seconds"] = sum(r.get("verifier_elapsed_seconds",0.) for r in results)
    summary["token_scope"] = ("returned best sequence only; internal beam expansions unmeasured"
                              if method=="beam4" else "returned completions including verification")
    return summary


def finish_cell(results, rows, dataset, model_tag, method):
    if len(rows) != EXPECTED[dataset]:
        raise ValueError("Cannot publish a partial split as full metrics")
    summary = cell_metrics(results, rows, dataset, model_tag, method)
    mfp = metric_path(model_tag, dataset, method)
    mfp.parent.mkdir(parents=True, exist_ok=True)
    if mfp.exists():
        prior = json.loads(mfp.read_text())
        for key in ("model","dataset","method","accuracy"):
            if prior.get(key) != summary[key]:
                raise ValueError(f"Existing metric mismatch at {mfp}: {key}")
        if prior.get("questions", prior.get("total",len(rows))) != len(rows):
            raise ValueError(f"Existing question count mismatch at {mfp}")
    else:
        tmp = mfp.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(mfp)
    print("[SUMMARY]",model_tag,dataset,method,len(rows),summary["accuracy"],flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", required=True, choices=["qwen7b", "qwen3b", "ds7b", "ds14b"])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--datasets", nargs="+", default=["gsm8k", "svamp", "asdiv", "math500", "mathqa"])
    ap.add_argument("--methods", nargs="+", default=["direct1", "cot1", "sc8", "bon8", "beam4"],
                    choices=["direct1", "cot1", "sc8", "bon8", "beam4"])
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.78)
    ap.add_argument("--batch-direct", type=int, default=16)
    args = ap.parse_args()

    rows_by_dataset = {ds: load_dataset_rows(ds) for ds in args.datasets}
    print("========== MODEL LOAD ==========")
    print("model_path =", args.model_path)
    print("model_tag =", args.model_tag)
    print("max_model_len =", args.max_model_len)
    print("gpu_memory_utilization =", args.gpu_memory_utilization)

    from vllm import LLM

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype="auto",
        trust_remote_code=True,
        enforce_eager=True,
    )
    failures = []
    for dataset in args.datasets:
        rows = rows_by_dataset[dataset]
        for method in args.methods:
            try:
                run_method(llm, rows, dataset, args.model_tag, method, args.batch_direct)
            except Exception as exc:
                failures.append((dataset, method, repr(exc)))
                print(f"[METHOD FAILED] {args.model_tag}/{dataset}/{method}: {type(exc).__name__}: {exc}")
    if failures:
        print("========== BASELINE RUN INCOMPLETE ==========")
        for dataset, method, error in failures:
            print(f"[FAILED CELL] {dataset}/{method}: {error}")
        raise SystemExit(1)
    print("========== BASELINE RUN FINISHED: ALL CELLS COMPLETE ==========")

if __name__ == "__main__":
    main()
