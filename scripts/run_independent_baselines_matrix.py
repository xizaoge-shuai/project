#!/usr/bin/env python3
"""Resumable independent baseline matrix runner for one model per GPU instance.
Methods: direct1, cot1, sc8, bon8, beam4.
Datasets: GSM8K, SVAMP, ASDiv, MATH500, MathQA, BBH Logical Deduction,
and BBH Formal Fallacies. Set MODEL_SET to one model tag.
"""
import os, re, gc, csv, json, time, math, traceback
from pathlib import Path
from collections import Counter
from fractions import Fraction
from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/predictions/independent_baselines_v2"
MET = ROOT / "outputs/metrics/independent_baselines_v2"
K, SEED = 8, 42

DATASETS = [
    ("gsm8k", ["data/processed/unified/gsm8k/test.jsonl"], "numeric", 1319),
    ("svamp", ["data/processed/unified/svamp/test.jsonl"], "numeric", 300),
    ("asdiv", ["data/processed/unified/asdiv/test_numeric_full.jsonl", "data/processed/unified/asdiv/test.jsonl"], "numeric", 2249),
    ("math500", ["data/processed/unified/math500/test.jsonl"], "numeric", 500),
    ("mathqa", ["data/processed/unified/mathqa/test.jsonl"], "choice", 500),
    ("bbh_logical_deduction_five_objects", ["data/processed/unified/bbh_logic/logical_deduction_five_objects.jsonl"], "free", 100),
    ("bbh_formal_fallacies", ["data/processed/unified/bbh_logic/formal_fallacies.jsonl"], "free", 100),
]
MODELS = {
    "qwen3b": ("/root/autodl-tmp/models/Qwen2.5-3B-Instruct", 8192, 0.58),
    "qwen7b": ("/root/autodl-tmp/models/Qwen2.5-7B-Instruct", 8192, 0.65),
    "deepseek7b": ("/root/autodl-tmp/models/DeepSeek-R1-Distill-Qwen-7B", 8192, 0.65),
    "deepseek14b": ("/root/autodl-tmp/models/DeepSeek-R1-Distill-Qwen-14B", 4096, 0.84),
}


def log(*items):
    print(*items, flush=True)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    return rows


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def field(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def extract_boxed(text):
    text = str(text or "")
    found, cursor = [], 0
    while True:
        start = text.find(r"\boxed{", cursor)
        if start < 0:
            break
        i, depth, buf = start + len(r"\boxed{"), 1, []
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
                buf.append(ch)
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    found.append("".join(buf))
                    break
                buf.append(ch)
            else:
                buf.append(ch)
            i += 1
        cursor = i + 1
    return found[-1].strip() if found else ""


def final_text(text):
    text = str(text or "").strip()
    boxed = extract_boxed(text)
    if boxed:
        return boxed
    matches = re.findall(r"(?:Final Answer|Answer)\s*[:：]\s*([^\n\r]+)", text, flags=re.I)
    if matches:
        return matches[-1].strip()
    if "####" in text:
        return text.rsplit("####", 1)[-1].strip().splitlines()[0]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def normalize(value, task_type):
    text = final_text(value).strip().strip("$ ").strip()
    if task_type == "choice":
        match = re.search(r"\b(?:option\s*)?\(?([A-E])\)?\b", text, re.I)
        return match.group(1).lower() if match else re.sub(r"\s+", " ", text.lower()).strip(" .")
    if task_type == "numeric":
        text = text.replace(",", "").replace(r"\left", "").replace(r"\right", "").replace("$", "")
        text = re.sub(r"\\(?:d?frac)\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
        text = text.replace("\\", "")
        text = re.sub(r"\s+", "", text)
        fractions = re.findall(r"[-+]?\d+(?:\.\d+)?/[-+]?\d+(?:\.\d+)?", text)
        if fractions:
            try:
                number = round(float(Fraction(fractions[-1])), 10)
                return str(int(number)) if number.is_integer() else f"{number:.10f}".rstrip("0").rstrip(".")
            except Exception:
                return fractions[-1]
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        if numbers:
            try:
                number = float(numbers[-1])
                return str(int(number)) if number.is_integer() else f"{number:.10f}".rstrip("0").rstrip(".")
            except Exception:
                return numbers[-1]
    return re.sub(r"\s+", " ", text.lower()).strip(" .,:;")


def load_dataset(name, paths, task_type, expected):
    source = next((ROOT / path for path in paths if (ROOT / path).is_file()), None)
    if source is None:
        raise FileNotFoundError(f"{name}: expected one of {paths}")
    raw = read_jsonl(source)
    rows = []
    for index, item in enumerate(raw):
        question = field(item, ("question", "problem", "input", "prompt"))
        gold = field(item, ("gold_answer", "answer", "target", "label", "output"))
        if not question or not gold:
            continue
        choices = item.get("options", item.get("choices", ""))
        if isinstance(choices, dict):
            choices = "\n".join(f"{key}. {value}" for key, value in choices.items())
        elif isinstance(choices, list):
            choices = "\n".join(f"{chr(65+j)}. {value}" for j, value in enumerate(choices))
        rows.append({
            "sample_id": field(item, ("sample_id", "question_id", "qid", "problem_id", "id")) or f"sample_{index}",
            "question": question, "gold_answer": gold,
            "choices": str(choices or ""), "subtask": str(item.get("subtask", "")),
        })
    rows = rows[:expected]
    if len(rows) != expected:
        raise RuntimeError(f"{name}: expected {expected} usable rows, got {len(rows)} from {source}")
    log("[DATA]", name, "source=", source, "rows=", len(rows))
    return rows


def build_prompt(row, dataset, method):
    question = row["question"]
    if row["choices"] and dataset == "mathqa":
        question += "\n\nOptions:\n" + row["choices"]
    if row["subtask"]:
        question = f"Task: {row['subtask']}\n\n{question}"
    prefix = (
        "You are a precise mathematical problem-solving assistant.\n"
        if dataset in ("gsm8k", "svamp", "asdiv", "math500", "mathqa")
        else "You are a careful logical reasoning assistant.\n"
    )
    instruction = (
        "Solve the problem and give the answer directly. Do not provide intermediate reasoning. "
        if method == "direct1"
        else "Reason carefully step by step. Check the logical and arithmetic consistency before answering. "
    )
    if dataset == "mathqa":
        ending = "The final answer must be the option letter only, A, B, C, D, or E."
    elif dataset.startswith("bbh_"):
        ending = "Give the exact final answer required by the question."
    else:
        ending = "End with exactly one final line: Final Answer: <answer>."
    return prefix + instruction + ending + "\n\nQuestion:\n" + question + "\n\nSolution:\n"


def verifier_prompt(question, reasoning, answer):
    return (
        "You are a strict reasoning verifier.\n\n"
        f"Problem:\n{question}\n\nCandidate reasoning:\n{str(reasoning)[-6000:]}\n\n"
        f"Candidate final answer:\n{answer}\n\n"
        "Is this candidate answer correct? Output exactly one token: 1 for correct, 0 for incorrect.\nAnswer:"
    )


def ptrue(output):
    try:
        completion = output.outputs[0]
        lp1 = lp0 = None
        for obj in completion.logprobs[0].values():
            token = getattr(obj, "decoded_token", getattr(obj, "token", ""))
            value = getattr(obj, "logprob", None)
            if value is None:
                continue
            token = str(token).replace("▁", " ").strip()
            if token == "1":
                lp1 = value if lp1 is None else max(lp1, value)
            elif token == "0":
                lp0 = value if lp0 is None else max(lp0, value)
        if lp1 is not None and lp0 is not None:
            maximum = max(lp1, lp0)
            a, b = math.exp(lp1 - maximum), math.exp(lp0 - maximum)
            return a / (a + b)
        if completion.text.strip().startswith("1"):
            return 0.9
        if completion.text.strip().startswith("0"):
            return 0.1
    except Exception:
        pass
    return 0.5


def token_limit(dataset, method):
    if method == "direct1":
        return 512
    if method in ("cot1", "beam4"):
        return 3072 if dataset == "math500" else 2048
    return 2048 if dataset == "math500" else 1536


def summarize(model, dataset, method, path):
    rows = read_jsonl(path)
    if not rows:
        return None
    n = len(rows)
    generated = sum(int(row.get("generated_tokens", 0)) for row in rows)
    verifier_generated = sum(int(row.get("verifier_generated_tokens", 0)) for row in rows)
    prompt = sum(int(row.get("prompt_tokens", 0)) for row in rows)
    truncated = sum(int(row.get("truncated", 0)) for row in rows)
    correct = sum(int(row.get("is_correct", 0)) for row in rows)
    result = {
        "model": model, "dataset": dataset, "method": method,
        "questions": n, "correct": correct, "accuracy": correct / n,
        "avg_generated_tokens": generated / n,
        "avg_verifier_generated_tokens": verifier_generated / n,
        "avg_total_generated_tokens": (generated + verifier_generated) / n,
        "avg_prompt_tokens": prompt / n,
        "avg_latency_seconds": sum(float(row.get("elapsed_seconds", 0)) for row in rows) / n,
        "truncated_candidates": truncated, "truncation_rate_per_question": truncated / n,
        "candidate_count": K if method in ("sc8", "bon8") else (4 if method == "beam4" else 1),
    }
    MET.mkdir(parents=True, exist_ok=True)
    (MET / f"{model}_{dataset}_{method}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log("[METRIC]", json.dumps(result, ensure_ascii=False))
    return result


def run_method(llm, model, dataset, task_type, rows, method):
    output_path = OUT / f"{model}_{dataset}_{method}.jsonl"
    existing = read_jsonl(output_path)
    done = {str(row["sample_id"]) for row in existing if "sample_id" in row}
    todo = [row for row in rows if row["sample_id"] not in done]
    log("\n[RUN]", model, dataset, method, "completed=", len(done), "pending=", len(todo))
    if not todo:
        summarize(model, dataset, method, output_path)
        return

    max_tokens = token_limit(dataset, method)
    if method == "direct1":
        params = SamplingParams(n=1, temperature=0.0, top_p=1.0, max_tokens=max_tokens, seed=SEED)
    elif method == "cot1":
        params = SamplingParams(n=1, temperature=0.2, top_p=0.9, max_tokens=max_tokens, seed=SEED)
    elif method in ("sc8", "bon8"):
        params = SamplingParams(n=K, temperature=0.7, top_p=0.95, max_tokens=max_tokens,
                                seed=SEED + (801 if method == "sc8" else 802))
    else:
        try:
            params = SamplingParams(n=1, best_of=4, use_beam_search=True,
                                    temperature=0.0, max_tokens=max_tokens, seed=SEED)
        except Exception as error:
            log("[SKIP BEAM]", repr(error))
            return

    batch_size = 2 if model == "deepseek14b" and method in ("sc8", "bon8") else (
        4 if method in ("sc8", "bon8") else 8
    )
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        prompts = [build_prompt(row, dataset, method) for row in batch]
        started = time.time()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        generation_seconds = time.time() - started
        candidate_groups, verifier_outputs = [], []
        verifier_seconds = 0.0

        if method in ("sc8", "bon8"):
            verifier_prompts = []
            for row, request in zip(batch, outputs):
                candidates = request.outputs
                parsed = [normalize(candidate.text, task_type) for candidate in candidates]
                candidate_groups.append((request, candidates, parsed))
                if method == "bon8":
                    verifier_prompts.extend(
                        verifier_prompt(row["question"], candidate.text, answer)
                        for candidate, answer in zip(candidates, parsed)
                    )
            if method == "bon8":
                verifier_params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, seed=SEED + 803)
                verifier_started = time.time()
                verifier_outputs = llm.generate(verifier_prompts, verifier_params, use_tqdm=False)
                verifier_seconds = time.time() - verifier_started

        records, score_offset = [], 0
        for row, request in zip(batch, outputs):
            gold = normalize(row["gold_answer"], task_type)
            verifier_tokens = 0
            if method in ("direct1", "cot1", "beam4"):
                candidate = request.outputs[0]
                candidates, parsed, scores = [candidate], [normalize(candidate.text, task_type)], []
                prediction = parsed[0]
                prompt_tokens = len(request.prompt_token_ids or [])
                truncated = int(candidate.finish_reason == "length")
                finish_reasons = [candidate.finish_reason]
            else:
                request, candidates, parsed = candidate_groups.pop(0)
                if method == "sc8":
                    valid = [answer for answer in parsed if answer]
                    prediction = Counter(valid).most_common(1)[0][0] if valid else (parsed[0] if parsed else "")
                    scores = []
                    prompt_tokens = len(request.prompt_token_ids or []) * len(candidates)
                else:
                    current = verifier_outputs[score_offset:score_offset + len(candidates)]
                    scores = [ptrue(item) for item in current]
                    verifier_tokens = sum(len(item.outputs[0].token_ids or []) for item in current)
                    prompt_tokens = len(request.prompt_token_ids or []) * len(candidates) + sum(
                        len(item.prompt_token_ids or []) for item in current
                    )
                    best = max(range(len(candidates)), key=lambda index: scores[index])
                    prediction = parsed[best] if parsed else ""
                    score_offset += len(candidates)
                truncated = sum(candidate.finish_reason == "length" for candidate in candidates)
                finish_reasons = [candidate.finish_reason for candidate in candidates]

            records.append({
                "sample_id": row["sample_id"], "dataset": dataset, "model": model,
                "method": method, "question": row["question"], "gold_answer": gold,
                "final_answer": prediction, "is_correct": int(bool(prediction) and prediction == gold),
                "candidate_answers": parsed, "candidate_ptrue": scores,
                "generated_tokens": sum(len(candidate.token_ids or []) for candidate in candidates),
                "prompt_tokens": prompt_tokens, "verifier_generated_tokens": verifier_tokens,
                "truncated": truncated, "finish_reasons": finish_reasons,
                "elapsed_seconds": (generation_seconds + verifier_seconds) / max(len(batch), 1),
                "max_new_tokens": max_tokens, "seed": SEED,
            })
        append_jsonl(output_path, records)
        log("[SAVED]", model, dataset, method, min(start + len(batch), len(todo)), "/", len(todo))
    summarize(model, dataset, method, output_path)


def clear_device_cache():
    try:
        import torch
        if hasattr(torch, "musa") and torch.musa.is_available():
            torch.musa.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)
    model_tag = os.environ.get("MODEL_SET", "").strip()
    if model_tag not in MODELS:
        raise ValueError("Set MODEL_SET to one of: " + ", ".join(MODELS))
    model_path, max_model_len, gpu_util = MODELS[model_tag]
    model_path = os.environ.get("MODEL_PATH_OVERRIDE", model_path)
    model_dir = Path(model_path)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Model config missing: {model_dir}")
    if not (list(model_dir.rglob("*.safetensors")) or list(model_dir.rglob("pytorch_model*.bin"))):
        raise FileNotFoundError(f"Model weights missing: {model_dir}")

    dataset_filter = os.environ.get("DATASET_SET", "all").split(",")
    selected = [spec for spec in DATASETS if dataset_filter == ["all"] or spec[0] in dataset_filter]
    loaded = [(name, task, load_dataset(name, paths, task, count))
              for name, paths, task, count in selected]

    log("\n========== BASELINE MATRIX ==========")
    log("MODEL:", model_tag, model_path)
    log("DATASETS:", [(name, len(rows)) for name, _, rows in loaded])
    log("METHODS: direct1, cot1, sc8, bon8, beam4")
    log("SC and BoN use independent generation; no candidate sharing.")
    log("SEED:", SEED, "CANDIDATES:", K)
    log("=====================================\n")

    llm = None
    try:
        llm = LLM(model=model_path, tensor_parallel_size=1, max_model_len=max_model_len,
                  gpu_memory_utilization=gpu_util, dtype="auto",
                  trust_remote_code=True, enforce_eager=True)
        for dataset, task_type, rows in loaded:
            for method in ("direct1", "cot1", "sc8", "bon8", "beam4"):
                try:
                    run_method(llm, model_tag, dataset, task_type, rows, method)
                except Exception as error:
                    log("[METHOD ERROR]", model_tag, dataset, method, repr(error))
                    traceback.print_exc()
    finally:
        if llm is not None:
            del llm
        gc.collect()
        clear_device_cache()

    summaries = []
    for path in sorted(MET.glob(f"{model_tag}_*.json")):
        try:
            summaries.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            pass
    if summaries:
        csv_path = MET / f"{model_tag}_ALL_BASELINES_SUMMARY.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
            writer.writeheader()
            writer.writerows(summaries)
    log("\n========== MODEL MATRIX FINISHED ==========")
    log("MODEL:", model_tag)
    log("SUMMARY:", MET / f"{model_tag}_ALL_BASELINES_SUMMARY.csv")


if __name__ == "__main__":
    main()
