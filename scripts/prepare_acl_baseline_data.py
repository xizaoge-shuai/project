#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare the fixed ACL baseline evaluation pools from public HF datasets."""
import hashlib
import json
import re
from pathlib import Path

from datasets import load_dataset

ROOT = Path("data/processed/unified")
EXPECTED = {"gsm8k": 1319, "svamp": 300, "asdiv": 2249, "math500": 500, "mathqa": 500, "bbh_logical5": 100, "bbh_formal": 100}

def numeric_answer(value):
    s = str(value or "").replace(",", "").replace("$", "").strip()
    if "####" in s:
        s = s.split("####")[-1].strip()
    found = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", s)
    if not found:
        return ""
    x = found[-1]
    if "/" in x:
        try:
            a, b = x.split("/", 1)
            return str(round(float(a) / float(b), 10)).rstrip("0").rstrip(".")
        except Exception:
            pass
    try:
        v = float(x)
        return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.10f}".rstrip("0").rstrip(".")
    except Exception:
        return x

def write_dataset(name, rows):
    out = ROOT / name / "test.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"[SAVED] {out} rows={len(rows)} sha256={digest}")
    return {"path": str(out), "rows": len(rows), "sha256": digest}

def main():
    manifest = {
        "sources": {
            "gsm8k": "openai/gsm8k:main/test",
            "svamp": "ChilleD/SVAMP:test",
            "asdiv": "EleutherAI/asdiv:validation (numeric-answer subset)",
            "math500": "HuggingFaceH4/MATH-500:test",
            "mathqa": "allenai/math_qa:test (first 500 examples)",
            "bbh_logical5": "lukaemon/bbh:logical_deduction_five_objects/test (first 100)",
            "bbh_formal": "lukaemon/bbh:formal_fallacies/test (first 100)",
        },
        "expected_counts": EXPECTED,
        "files": {},
    }

    print("[DOWNLOAD] GSM8K")
    ds = load_dataset("openai/gsm8k", "main", split="test", trust_remote_code=True)
    rows = []
    for i, r in enumerate(ds):
        rows.append({
            "sample_id": f"gsm8k_test_{i}",
            "question": str(r["question"]),
            "context": "",
            "answer": str(r["answer"]),
            "gold_answer": str(r["answer"]),
            "dataset": "gsm8k",
        })
    if len(rows) != EXPECTED["gsm8k"]:
        raise RuntimeError(f"GSM8K expected {EXPECTED['gsm8k']}, got {len(rows)}")
    manifest["files"]["gsm8k"] = write_dataset("gsm8k", rows)

    print("[DOWNLOAD] SVAMP")
    ds = load_dataset("ChilleD/SVAMP", split="test")
    rows = []
    for i, r in enumerate(ds):
        q = str(r.get("question_concat") or (str(r.get("Body", "")) + " " + str(r.get("Question", "")))).strip()
        ans = str(r.get("Answer", r.get("answer", "")))
        rows.append({
            "sample_id": f"svamp_test_{i}",
            "question": q,
            "context": "",
            "answer": ans,
            "gold_answer": ans,
            "dataset": "svamp",
        })
    if len(rows) != EXPECTED["svamp"]:
        raise RuntimeError(f"SVAMP expected {EXPECTED['svamp']}, got {len(rows)}")
    manifest["files"]["svamp"] = write_dataset("svamp", rows)

    print("[DOWNLOAD] ASDiv")
    ds = load_dataset("EleutherAI/asdiv", split="validation")
    rows = []
    for i, r in enumerate(ds):
        ans = numeric_answer(r.get("answer", ""))
        if not ans:
            continue
        q = (str(r.get("body", "")) + " " + str(r.get("question", ""))).strip()
        rows.append({
            "sample_id": f"asdiv_numeric_test_{i}",
            "question": q,
            "context": "",
            "answer": ans,
            "gold_answer": ans,
            "dataset": "asdiv",
        })
    if len(rows) != EXPECTED["asdiv"]:
        raise RuntimeError(
            f"ASDiv numeric subset expected {EXPECTED['asdiv']}, got {len(rows)}. "
            "Do not silently truncate; inspect the numeric-answer filter against the previous manifest."
        )
    manifest["files"]["asdiv"] = write_dataset("asdiv", rows)

    print("[DOWNLOAD] MATH500")
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = []
    for i, r in enumerate(ds):
        rows.append({
            "sample_id": f"math500_test_{i}",
            "question": str(r["problem"]),
            "context": "",
            "answer": str(r["answer"]),
            "gold_answer": str(r["answer"]),
            "dataset": "math500",
            "subject": str(r.get("subject", "")),
            "level": r.get("level"),
        })
    if len(rows) != EXPECTED["math500"]:
        raise RuntimeError(f"MATH500 expected {EXPECTED['math500']}, got {len(rows)}")
    manifest["files"]["math500"] = write_dataset("math500", rows)

    print("[DOWNLOAD] MathQA")
    ds = load_dataset("allenai/math_qa", "default", split="test", trust_remote_code=True)
    rows = []
    for i, r in enumerate(ds.select(range(min(500, len(ds))))):
        rows.append({
            "sample_id": f"mathqa_test_{i}",
            "question": str(r["Problem"]),
            "context": str(r["options"]),
            "answer": str(r["correct"]),
            "gold_answer": str(r["correct"]),
            "dataset": "mathqa",
        })
    if len(rows) != EXPECTED["mathqa"]:
        raise RuntimeError(f"MathQA expected {EXPECTED['mathqa']}, got {len(rows)}")
    manifest["files"]["mathqa"] = write_dataset("mathqa", rows)


    print("[DOWNLOAD] BBH logical deduction (five objects)")
    ds = load_dataset("lukaemon/bbh", "logical_deduction_five_objects", split="test")
    rows = []
    for i, r in enumerate(ds.select(range(100))):
        rows.append({
            "sample_id": f"bbh_logical5_test_{i}",
            "question": str(r["input"]),
            "context": "",
            "answer": str(r["target"]),
            "gold_answer": str(r["target"]),
            "dataset": "bbh_logical5",
        })
    if len(rows) != EXPECTED["bbh_logical5"]:
        raise RuntimeError(f"BBH logical5 expected {EXPECTED['bbh_logical5']}, got {len(rows)}")
    out = ROOT / "bbh_logic" / "logical_deduction_five_objects.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest["files"]["bbh_logical5"] = {
        "path": str(out), "rows": len(rows),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest()
    }
    print(f"[SAVED] {out} rows={len(rows)} sha256={manifest['files']['bbh_logical5']['sha256']}")

    print("[DOWNLOAD] BBH formal fallacies")
    ds = load_dataset("lukaemon/bbh", "formal_fallacies", split="test")
    rows = []
    for i, r in enumerate(ds.select(range(100))):
        rows.append({
            "sample_id": f"bbh_formal_test_{i}",
            "question": str(r["input"]),
            "context": "",
            "answer": str(r["target"]),
            "gold_answer": str(r["target"]),
            "dataset": "bbh_formal",
        })
    if len(rows) != EXPECTED["bbh_formal"]:
        raise RuntimeError(f"BBH formal expected {EXPECTED['bbh_formal']}, got {len(rows)}")
    out = ROOT / "bbh_logic" / "formal_fallacies.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest["files"]["bbh_formal"] = {
        "path": str(out), "rows": len(rows),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest()
    }
    print(f"[SAVED] {out} rows={len(rows)} sha256={manifest['files']['bbh_formal']['sha256']}")

    out = Path("reproducibility/manifests/acl_baseline_data_manifest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[MANIFEST]", out)
    print("[DONE] all five fixed evaluation pools prepared")

if __name__ == "__main__":
    main()
