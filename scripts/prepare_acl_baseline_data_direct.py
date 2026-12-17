#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare ACL baseline pools from pinned/raw files without Hub dataset-script APIs.

This intentionally downloads ordinary JSON/Parquet/ZIP files directly. It does
not call the Hub dataset metadata API and does not use trust_remote_code.
"""
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path

from datasets import load_dataset

ROOT = Path("data/processed/unified")
RAW = Path("data/raw/acl_baseline_sources")
EXPECTED = {
    "gsm8k": 1319,
    "svamp": 300,
    "asdiv": 2249,
    "math500": 500,
    "mathqa": 500,
    "bbh_logical5": 100,
    "bbh_formal": 100,
}
SOURCES = {
    "gsm8k": [
        "https://hf-mirror.com/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
        "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
    ],
    "svamp": [
        "https://hf-mirror.com/datasets/ChilleD/SVAMP/resolve/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef/test.json",
        "https://huggingface.co/datasets/ChilleD/SVAMP/resolve/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef/test.json",
    ],
    "asdiv": [
        "https://hf-mirror.com/datasets/EleutherAI/asdiv/resolve/main/asdiv/validation-00000-of-00001.parquet",
        "https://huggingface.co/datasets/EleutherAI/asdiv/resolve/main/asdiv/validation-00000-of-00001.parquet",
    ],
    "math500": [
        "https://hf-mirror.com/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
        "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
    ],
    "mathqa": [
        "https://math-qa.github.io/math-QA/data/MathQA.zip",
    ],
    "bbh_logical5": [
        "https://hf-mirror.com/datasets/lukaemon/bbh/resolve/main/logical_deduction_five_objects/test-00000-of-00001.parquet",
        "https://huggingface.co/datasets/lukaemon/bbh/resolve/main/logical_deduction_five_objects/test-00000-of-00001.parquet",
    ],
    "bbh_formal": [
        "https://hf-mirror.com/datasets/lukaemon/bbh/resolve/main/formal_fallacies/test-00000-of-00001.parquet",
        "https://huggingface.co/datasets/lukaemon/bbh/resolve/main/formal_fallacies/test-00000-of-00001.parquet",
    ],
}


def download(name):
    RAW.mkdir(parents=True, exist_ok=True)
    suffix = {
        "gsm8k": ".parquet",
        "svamp": ".json",
        "asdiv": ".parquet",
        "math500": ".jsonl",
        "mathqa": ".zip",
        "bbh_logical5": ".parquet",
        "bbh_formal": ".parquet",
    }[name]
    target = RAW / (name + suffix)
    if target.is_file() and target.stat().st_size > 100:
        print(f"[CACHE] {name}: {target} ({target.stat().st_size} bytes)", flush=True)
        return target

    part = target.with_suffix(target.suffix + ".part")
    if part.exists():
        part.unlink()
    errors = []
    for url in SOURCES[name]:
        print(f"[DOWNLOAD] {name}: {url}", flush=True)
        try:
            result = subprocess.run(
                [
                    "curl", "-fL", "--retry", "2", "--retry-delay", "3",
                    "--connect-timeout", "20", "--max-time", "600",
                    "-o", str(part), url,
                ],
                check=False,
            )
            if result.returncode == 0 and part.is_file() and part.stat().st_size > 100:
                part.replace(target)
                print(f"[DOWNLOADED] {name}: {target} ({target.stat().st_size} bytes)", flush=True)
                return target
            errors.append(f"{url}: curl exit={result.returncode}")
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Failed to download {name}: " + " | ".join(errors))


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        for key in ("data", "examples", "test"):
            if isinstance(obj.get(key), list):
                return obj[key]
        raise ValueError(f"Unexpected JSON object in {path}: keys={list(obj)[:20]}")
    if not isinstance(obj, list):
        raise ValueError(f"Expected JSON list in {path}")
    return obj


def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception as exc:
                    raise ValueError(f"Invalid JSONL {path}:{line_no}: {exc}") from exc
    return rows


def read_parquet(path):
    ds = load_dataset("parquet", data_files={"data": str(path)}, split="data")
    return [dict(row) for row in ds]


def numeric_answer(value):
    s = str(value or "").strip().replace(",", "")
    s = s.replace("$", "").replace("€", "").replace("£", "").replace("%", "")
    s = re.sub(r"\s*\([^()]*\)\s*$", "", s).strip()
    return s if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s) else ""


def write_jsonl(relative_path, rows):
    out = ROOT / relative_path
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(out)
    print(f"[SAVED] {out} rows={len(rows)} sha256={digest}", flush=True)
    return {"path": str(out), "rows": len(rows), "sha256": digest}


def main():
    print("[INFO] Direct-file mode: no Hub metadata API; no trust_remote_code.", flush=True)
    raw = {name: download(name) for name in SOURCES}
    prepared = {}

    print("[PARSE] GSM8K", flush=True)
    rows = read_parquet(raw["gsm8k"])
    prepared["gsm8k"] = [
        {
            "sample_id": f"gsm8k_test_{i}",
            "question": str(r["question"]),
            "context": "",
            "answer": str(r["answer"]),
            "gold_answer": str(r["answer"]),
            "dataset": "gsm8k",
        }
        for i, r in enumerate(rows)
    ]

    print("[PARSE] SVAMP", flush=True)
    rows = read_json(raw["svamp"])
    svamp = []
    for i, r in enumerate(rows):
        q = str(r.get("question_concat") or "").strip()
        if not q:
            q = (str(r.get("Body", "")) + " " + str(r.get("Question", ""))).strip()
        ans = str(r.get("Answer", r.get("answer", ""))).strip()
        svamp.append({
            "sample_id": f"svamp_test_{i}",
            "question": q,
            "context": "",
            "answer": ans,
            "gold_answer": ans,
            "dataset": "svamp",
        })
    prepared["svamp"] = svamp

    print("[PARSE] ASDiv", flush=True)
    rows = read_parquet(raw["asdiv"])
    asdiv = []
    for i, r in enumerate(rows):
        ans = numeric_answer(r.get("answer", ""))
        if not ans:
            continue
        q = (str(r.get("body", "")) + " " + str(r.get("question", ""))).strip()
        asdiv.append({
            "sample_id": f"asdiv_numeric_test_{i}",
            "question": q,
            "context": "",
            "answer": ans,
            "gold_answer": ans,
            "dataset": "asdiv",
        })
    prepared["asdiv"] = asdiv

    print("[PARSE] MATH500", flush=True)
    rows = read_jsonl(raw["math500"])
    prepared["math500"] = [
        {
            "sample_id": f"math500_test_{i}",
            "question": str(r["problem"]),
            "context": "",
            "answer": str(r["answer"]),
            "gold_answer": str(r["answer"]),
            "dataset": "math500",
            "subject": str(r.get("subject", "")),
            "level": r.get("level"),
        }
        for i, r in enumerate(rows)
    ]

    print("[PARSE] MathQA", flush=True)
    with zipfile.ZipFile(raw["mathqa"]) as zf:
        member = next((n for n in zf.namelist() if n.endswith("/test.json") or n == "test.json"), None)
        if member is None:
            raise RuntimeError("MathQA.zip does not contain test.json")
        mathqa_all = json.loads(zf.read(member).decode("utf-8"))
    prepared["mathqa"] = [
        {
            "sample_id": f"mathqa_test_{i}",
            "question": str(r["Problem"]),
            "context": str(r["options"]),
            "answer": str(r["correct"]),
            "gold_answer": str(r["correct"]),
            "dataset": "mathqa",
        }
        for i, r in enumerate(mathqa_all[:500])
    ]

    print("[PARSE] BBH logical deduction five objects", flush=True)
    rows = read_parquet(raw["bbh_logical5"])
    prepared["bbh_logical5"] = [
        {
            "sample_id": f"bbh_logical5_test_{i}",
            "question": str(r["input"]),
            "context": "",
            "answer": str(r["target"]),
            "gold_answer": str(r["target"]),
            "dataset": "bbh_logical5",
        }
        for i, r in enumerate(rows[:100])
    ]

    print("[PARSE] BBH formal fallacies", flush=True)
    rows = read_parquet(raw["bbh_formal"])
    prepared["bbh_formal"] = [
        {
            "sample_id": f"bbh_formal_test_{i}",
            "question": str(r["input"]),
            "context": "",
            "answer": str(r["target"]),
            "gold_answer": str(r["target"]),
            "dataset": "bbh_formal",
        }
        for i, r in enumerate(rows[:100])
    ]

    for name, expected in EXPECTED.items():
        actual = len(prepared.get(name, []))
        if actual != expected:
            raise RuntimeError(
                f"{name}: expected {expected} rows, got {actual}; "
                "no evaluation pool has been written."
            )
        for i, row in enumerate(prepared[name]):
            if not row.get("question") or not row.get("gold_answer"):
                raise RuntimeError(f"{name}: empty question/gold at row {i}")

    manifest = {
        "benchmark": "ACL independent-baseline evaluation pools",
        "source_mode": "direct raw files; no Hub dataset loading scripts",
        "expected_counts": EXPECTED,
        "files": {},
    }
    manifest["files"]["gsm8k"] = write_jsonl(Path("gsm8k") / "test.jsonl", prepared["gsm8k"])
    manifest["files"]["svamp"] = write_jsonl(Path("svamp") / "test.jsonl", prepared["svamp"])
    manifest["files"]["asdiv"] = write_jsonl(Path("asdiv") / "test.jsonl", prepared["asdiv"])
    manifest["files"]["math500"] = write_jsonl(Path("math500") / "test.jsonl", prepared["math500"])
    manifest["files"]["mathqa"] = write_jsonl(Path("mathqa") / "test.jsonl", prepared["mathqa"])
    manifest["files"]["bbh_logical5"] = write_jsonl(
        Path("bbh_logic") / "logical_deduction_five_objects.jsonl", prepared["bbh_logical5"]
    )
    manifest["files"]["bbh_formal"] = write_jsonl(
        Path("bbh_logic") / "formal_fallacies.jsonl", prepared["bbh_formal"]
    )

    manifest_path = Path("reproducibility/manifests/acl_baseline_data_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[MANIFEST]", manifest_path, flush=True)
    print("[DONE] all seven evaluation pools prepared; total=5068", flush=True)


if __name__ == "__main__":
    main()
