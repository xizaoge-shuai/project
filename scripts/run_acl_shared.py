"""Fixed, nested ACL pilot. Run from the repository root with python -m scripts.run_acl_shared.

The Qwen study measures answer-level confirmation with PCE/CLR/judge disabled.
Each qid has three initial paths and four groups of four extra paths. Use
groups 303/404/505 for the fixed comparison, with 606 reserved for sensitivity.
DS7B and opt-in DS14B run paired MATH500 length comparisons. Old outputs are read only.
"""
import argparse
import collections
from contextlib import ExitStack
import errno
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import select as io_select
import signal
import statistics
import time

from scripts import run_independent_baselines_v2 as base

MODELS = {"qwen3b": "Qwen2.5-3B-Instruct", "qwen7b": "Qwen2.5-7B-Instruct",
          "ds7b": "DeepSeek-R1-Distill-Qwen-7B", "ds14b": "DeepSeek-R1-Distill-Qwen-14B"}
CAP = {"svamp": 384, "gsm8k": 256, "math500": 1024, "mathqa": 768, "asdiv": 384}
PAIRED = {"ds7b", "ds14b"}
INITIAL = (42, 101, 202)
GROUPS = (303, 404, 505, 606)
ROOT = Path("outputs/acl_shared_v1")
PROTOCOL = "acl-chat-v1"
FINAL = re.compile(r"(?:final\s+answer\s*[:：]|####)\s*([^\n]+)", re.I)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dumps(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dumps(data) + "\n", encoding="utf8")
    tmp.replace(path)


def select(rows, dataset, limit):
    if len(set(r["sample_id"] for r in rows)) != len(rows):
        raise ValueError(f"Duplicate qid in {dataset}")
    ranked = sorted(rows, key=lambda r: digest("acl-42/" + dataset + "/" + r["sample_id"]))
    return ranked[:limit] if limit else ranked


def old_summary(tag):
    """Never append, truncate, or repair an independent run."""
    report = {}
    for p in sorted((Path("outputs/predictions/independent_baselines_v2") / tag).glob("*.jsonl")):
        ds, _, method = p.stem.rpartition("_")
        if ds not in base.EXPECTED:
            continue
        seen, errors = set(), 0
        good = tokens = truncated = candidates = 0
        sec = 0.
        with p.open("rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    qid = row["sample_id"]
                    if (row["model"], row["dataset"], row["method"]) != (tag, ds, method) or qid in seen:
                        raise ValueError("duplicate or inconsistent")
                    choices = row["candidates"]
                    if not qid or not choices or not isinstance(row["correct"], bool):
                        raise ValueError("incomplete")
                    n_tok = int(row["total_generated_tokens"])
                    elapsed = float(row["elapsed_seconds"])
                    n_cut = sum(c.get("finish_reason") == "length" for c in choices)
                except (ValueError, TypeError, KeyError, AttributeError):
                    errors += 1
                    continue
                seen.add(qid)
                good += row["correct"]
                tokens += n_tok
                candidates += len(choices)
                truncated += n_cut
                sec += elapsed
        n = len(seen)
        metric = base.metric_path(tag, ds, method)
        ok = n == base.EXPECTED[ds] and not errors and metric.exists()
        if ok:
            expected = {r["sample_id"] for r in base.load_dataset_rows(ds)}
            ok = seen == expected and len(expected) == n
        report[p.stem] = dict(rows=n, expected=base.EXPECTED[ds], invalid=errors,
                             complete=ok, accuracy=good/n if ok else None,
                             generated_tokens_observed=tokens, seconds_observed=sec,
                             truncated_candidates_observed=truncated, candidates_observed=candidates)
        print("[OLD]", tag, p.stem, dumps(report[p.stem]), flush=True)
    save(ROOT / tag / "old_inventory.json", report)


def running():
    for p in Path("/proc").glob("[0-9]*"):
        try:
            args = p.joinpath("cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")
            if args[0]:
                yield int(p.name), args
        except (OSError, IndexError):
            continue


def matrix_args(tag):
    return ["/usr/bin/python", "-u", "scripts/run_independent_baselines_v2.py",
            "--model-tag", tag, "--model-path", "/root/autodl-tmp/models/" + MODELS[tag],
            "--datasets", "gsm8k", "svamp", "asdiv", "math500", "mathqa", "bbh_logical5",
            "bbh_formal", "--methods", "direct1", "cot1", "sc8", "bon8", "beam4",
            "--max-model-len", "4096", "--gpu-memory-utilization",
            "0.78" if tag == "ds14b" else "0.60", "--batch-direct", "8"]


def proc_info(pid):
    """Identity excludes PPID, which changes when a parent exits."""
    p = Path("/proc") / str(pid)
    try:
        fields = (p / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] in ("Z", "X"):
            return None
        args = (p / "cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")
        return (fields[19], (p / "cwd").resolve(strict=True), args), int(fields[1])
    except (FileNotFoundError, ProcessLookupError):
        return None


def prior_orphan(tag, pid, engine, ppid):
    # A reparented core should still have its original watcher log open.
    log = Path("outputs/logs/acl_baseline_matrix") / (tag + ".log")
    for fd in ("1", "2"):
        try:
            if (Path("/proc") / str(engine) / "fd" / fd).samefile(log):
                return True
        except OSError:
            pass
    # Some runtimes redirect stdio. Require an earlier failed handoff for this pair.
    previous = Path("outputs/logs/acl_shared_v1") / (tag + ".log")
    if ppid != 1 or not previous.is_file():
        return False
    marker = f"[HANDOFF] stopping previous matrix {tag} {pid}"
    tail = previous.read_text(errors="replace").rsplit(marker, 1)
    return len(tail) == 2 and f"[WAIT] existing runner/engine [{engine}]" in tail[1]


def pin_target(stack, pid):
    if pid is None:
        return None
    if pid <= 1 or pid == os.getpid():
        raise ValueError("Unsafe PID")
    fd = None
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        try:
            fd = os.pidfd_open(pid)
            stack.callback(os.close, fd)
        except ProcessLookupError:
            return None
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EPERM, errno.EINVAL):
                raise
    info = proc_info(pid)
    if info is None:
        return None
    identity, parent = info
    if identity[1] != Path.cwd():
        raise RuntimeError(f"Wrong project directory for PID {pid}")
    return pid, fd, identity, parent


def send_target(target, sig):
    pid, fd, identity, _ = target
    current = proc_info(pid)
    if current is None:
        return False
    if current[0] != identity:
        raise RuntimeError(f"Identity changed for PID {pid}, refusing signal")
    print("[SIGNAL]", pid, sig.name, flush=True)
    try:
        if fd is None:
            os.kill(pid, sig)
        else:
            signal.pidfd_send_signal(fd, sig)
    except ProcessLookupError:
        return False
    return True


def wait_gone(target, seconds):
    # argv can disappear during teardown before the kernel reaps the process.
    # Wait for exit independently of argv. Re-check all fields before escalation.
    pid, fd, identity, _ = target
    if fd is not None:
        poll = io_select.poll()
        poll.register(fd, io_select.POLLIN)
        return bool(poll.poll(seconds * 1000))
    for _ in range(seconds * 4):
        info = proc_info(pid)
        if info is None or info[0][0] != identity[0]:
            return True
        time.sleep(.25)
    info = proc_info(pid)
    return info is None or info[0][0] != identity[0]


def handoff(tag, pid, engine=None):
    """Verify both targets before stopping either. Never signal a process group."""
    if engine is not None and (pid is None or pid == engine):
        raise ValueError("Supply distinct original matrix and EngineCore PIDs")
    with ExitStack() as stack:
        runner = pin_target(stack, pid)
        core = pin_target(stack, engine)
        if runner and runner[2][2] != matrix_args(tag):
            raise RuntimeError(f"PID {pid} changed or wrong machine; no signal sent")
        if core:
            if core[2][2][0].strip() != "VLLM::EngineCore":
                raise RuntimeError(f"PID {engine} is not the expected EngineCore")
            if not (core[3] == pid if runner else prior_orphan(tag, pid, engine, core[3])):
                raise RuntimeError(f"Cannot link EngineCore {engine} to {tag} matrix {pid}")
        if runner:
            print("[HANDOFF] stopping previous matrix", tag, pid, flush=True)
            send_target(runner, signal.SIGTERM)
            if core and not wait_gone(runner, 20):
                raise RuntimeError("Matrix still running, leaving its engine alone")
        if core and send_target(core, signal.SIGTERM) and not wait_gone(core, 12):
            send_target(core, signal.SIGKILL)
            if not wait_gone(core, 10):
                raise RuntimeError(f"EngineCore {engine} still present, no new GPU load")
    for _ in range(90):
        busy = [i for i, a in running() if any(x.endswith("/run_independent_baselines_v2.py") for x in a)
                or a[0].startswith(("VLLM::EngineCore", "VLLM::Worker"))]
        if not busy:
            print("[HANDOFF COMPLETE] No previous runner or engine found", flush=True)
            return
        print("[WAIT] existing runner/engine", busy, flush=True)
        time.sleep(2)
    raise RuntimeError("Previous engine still present; no new GPU load")


def specs(tag, ds):
    if tag in PAIRED:
        return [(str(cap), s, 1, .6, .95, cap) for cap in (1024, 8192) for s in INITIAL]
    return ([("initial", s, 1, .2, .9, 1024) for s in INITIAL] +
            [("pool", s, 4, .8, .95, CAP[ds]) for s in GROUPS])


def extract(text, ds):
    # Do not silently treat an intermediate numeral in a truncated trace as its answer.
    text = text.rsplit("</think>", 1)[-1].replace("**", "")
    hits = FINAL.findall(text)
    boxed = base.extract_boxed(text)
    answer = (hits[-1].strip() if hits else boxed)
    if ds == "math500":
        if r"\boxed" in text and not boxed:
            return ""
        return base.strip_math(boxed or answer)
    if ds == "mathqa":
        answer = re.sub(r"^(?:option|choice)\s+", "", answer, flags=re.I)
        match = re.fullmatch(r"[\s$({\[]*([a-e])[\s$)}\].]*", boxed or answer, re.I)
        return match[1].lower() if match else ""
    value = boxed or answer
    value = re.sub(r"\\(?:d?frac)\{(-?\d+)\}\{(\d+)\}", r"\1/\2", value)
    return base.numeric_value(value)


def make_record(tag, ds, row, plan, replies, prompt_hash):
    if len(plan) != len(replies):
        raise RuntimeError("Missing request")
    gold = base.normalize_answer(row["gold_answer"], ds)
    if not gold:
        raise ValueError("Missing normalized gold")
    groups = []
    for (role, seed, n, temp, top_p, cap), reply in zip(plan, replies):
        outputs = sorted(reply.outputs, key=lambda c: c.index)
        if [c.index for c in outputs] != list(range(n)):
            raise RuntimeError("Missing/duplicate candidate")
        paths = []
        for c in outputs:
            if c.finish_reason not in ("stop", "length") or not c.token_ids or len(c.token_ids) > cap:
                raise RuntimeError("Invalid completion; inspect backend")
            ans = extract(c.text, ds)
            paths.append(dict(index=c.index, text=c.text, answer=ans, correct=bool(ans and ans == gold),
                              tokens=len(c.token_ids), finish_reason=c.finish_reason))
        groups.append(dict(role=role, seed=seed, temperature=temp, top_p=top_p, max_tokens=cap,
                           prompt_tokens=len(reply.prompt_token_ids), paths=paths))
    return dict(model=tag, dataset=ds, protocol=PROTOCOL, row=row, gold=gold,
                prompt_hash=prompt_hash, groups=groups)


def validate(record, tag, ds, row):
    if (record["model"], record["dataset"], record["protocol"], record["row"]) != (tag, ds, PROTOCOL, row):
        raise ValueError("Incompatible checkpoint")
    actual = [(g["role"], g["seed"], len(g["paths"]), g["temperature"], g["top_p"], g["max_tokens"])
              for g in record["groups"]]
    if actual != specs(tag, ds):
        raise ValueError("Incompatible sample budget")
    for g in record["groups"]:
        for i, p in enumerate(g["paths"]):
            if p["index"] != i or not 0 < p["tokens"] <= g["max_tokens"] or p["finish_reason"] not in ("stop", "length"):
                raise ValueError("Invalid saved sample")
            if p["answer"] != extract(p["text"], ds) or p["correct"] != bool(p["answer"] and p["answer"] == record["gold"]):
                raise ValueError("Saved extraction differs")
    if record["gold"] != base.normalize_answer(row["gold_answer"], ds):
        raise ValueError("Gold mismatch")


def vote(paths):
    ranked = collections.Counter(p["answer"] for p in paths if p["answer"]).most_common(1)
    return ranked[0][0] if ranked else ""


def guarded(initial, extra):
    """Fixed answer-only variant. No selection using correctness labels."""
    cur = vote(initial)
    counts = collections.Counter(p["answer"] for group in extra for p in group if p["answer"])
    if not counts:
        return cur
    top, total = counts.most_common(1)[0]
    support = sum(any(p["answer"] == top for p in group) for group in extra)
    current_count = sum(p["answer"] == cur for p in initial)
    if (top == cur or total < 3 or support < 2 or total - counts[cur] < 1
            or sum(v == total for v in counts.values()) > 1
            or (cur and current_count >= 2 and total < 8)):
        return cur
    return top


def result(paths, ans=None):
    return dict(answer=vote(paths) if ans is None else ans, paths=len(paths),
                generated=sum(p["tokens"] for p in paths),
                cut=sum(p["finish_reason"] == "length" for p in paths))


def replay(record):
    groups = record["groups"]
    qid = record["row"]["sample_id"]
    if record["model"] in PAIRED:
        return {role: result([g["paths"][0] for g in groups if g["role"] == role])
                for role in ("1024", "8192")}, []
    init = [g["paths"][0] for g in groups[:3]]
    pool = [g["paths"] for g in groups[3:]]
    extra = [p for group in pool for p in group]
    cur = vote(init)
    trigger = not cur or any(p["answer"] != cur for p in init)
    used = init + extra[:12] if trigger else init
    decisions = {"initial3": result(init), "merge": result(used),
                 "guard": result(used, guarded(init, pool[:3]) if trigger else cur)}
    for k in (1, 4, 6, 8, 12, 16):
        decisions[f"sc{k}"] = result(extra[:k])
    rng = random.Random(digest("replay42/" + record["dataset"] + "/" + qid))
    draws = [guarded(init, rng.sample(pool, 3)) if trigger else cur for _ in range(200)]
    return decisions, draws


def score(pairs):
    n = len(pairs)
    f = sum(not a and b for a, b in pairs)
    b = sum(a and not b for a, b in pairs)
    flips = f + b
    p = min(1., 2 * sum(math.comb(flips, i) for i in range(min(f, b)+1)) / (2 ** flips))
    import numpy as np
    sam = np.random.default_rng(42).multinomial(n, [f/n, b/n, 1-(f+b)/n], size=10000)
    ci = np.quantile((sam[:, 0] - sam[:, 1])*100/n, [.025, .975]).tolist()
    return dict(fixed=f, broken=b, delta_pp=100*(f-b)/n, mcnemar_p=p, bootstrap95_pp=ci)


def paired_metrics(decisions, baseline):
    n = len(decisions)
    metrics = {}
    refs = [r["methods"][baseline] for r in decisions]
    for name in decisions[0]["methods"]:
        rows = [r["methods"][name] for r in decisions]
        pc = score([(a["correct"], b["correct"]) for a, b in zip(refs, rows)])
        changed = sum(a["answer"] != b["answer"] for a, b in zip(refs, rows))
        invalid_fixed = sum(not a["answer"] and b["correct"] for a, b in zip(refs, rows))
        wrong = sum(not a["correct"] for a in refs)
        total = sum(x["paths"] for x in rows)
        pc.update(accuracy=sum(x["correct"] for x in rows)/n, changed=changed,
                  wrong_to_wrong=changed-pc["fixed"]-pc["broken"], initially_unparsed_fixed=invalid_fixed,
                  parsed_wrong_fixed=pc["fixed"]-invalid_fixed,
                  precision=pc["fixed"]/changed if changed else None,
                  recall=pc["fixed"]/wrong if wrong else None,
                  f1=2*pc["fixed"]/(changed+wrong) if changed+wrong else None,
                  unparsed=sum(not x["answer"] for x in rows)/n,
                  generated_tokens_per_q=sum(x["generated"] for x in rows)/n,
                  prompt_tokens_per_q=(sum(x["prompt"] for x in rows)/n
                                       if all(x["prompt"] is not None for x in rows) else None),
                  replay_requests_per_q=sum(x["requests"] for x in rows)/n,
                  harm=pc["broken"]/changed if changed else None,
                  safe_p=pc["fixed"]/(pc["fixed"]+pc["broken"]) if pc["fixed"]+pc["broken"] else None,
                  paths_per_q=total/n, length_rate=sum(x["cut"] for x in rows)/total)
        pc["fixed_with_reference_length_stop"] = sum(
            not a["correct"] and b["correct"] and a["cut"] > 0 for a, b in zip(refs, rows))
        metrics[name] = pc
    return metrics


def gsm8k_decisions(tag, method, source):
    """Read independent v2 rows. Only SC prefixes use the eight archived draws."""
    data, pools = {}, {}
    path = base.output_path(tag, "gsm8k", method)
    width = 8 if method == "sc8" else 1
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            qid = row["sample_id"]
            if (qid in data or qid not in source or
                    (row["model"], row["dataset"], row["method"]) != (tag, "gsm8k", method)):
                raise ValueError(f"Unexpected or duplicate {method} ID {qid}")
            if any(row[k] != source[qid][k] for k in ("question", "gold_answer")):
                raise ValueError(f"Source mismatch at {method}/{qid}")
            paths = row["candidates"]
            if (len(paths) != width or any(p["tokens"] < 0 for p in paths)
                    or sum(p["tokens"] for p in paths) != row["total_generated_tokens"]):
                raise ValueError(f"Invalid candidate count or token sum at {method}/{qid}")
            per_q = {}
            for k in ((1, 2, 3, 4, 6, 8) if width == 8 else (1,)):
                prefix = paths[:k]
                answer = (base.majority_answer([x["answer"] for x in prefix], "gsm8k")
                          if width == 8 else prefix[0]["answer"])
                normalized = base.normalize_answer(answer, "gsm8k")
                correct = base.is_correct(answer, row["gold_answer"], "gsm8k")
                if k == width and (normalized != row["normalized_prediction"] or correct is not row["correct"]):
                    raise ValueError(f"Archived scorer mismatch at {method}/{qid}")
                name = f"sc{k}" if width == 8 else method
                item = result(prefix, normalized)
                item.update(correct=correct, prompt=row.get("prompt_tokens"), requests=1,
                            observed_seconds=row.get("elapsed_seconds") if k == width else None)
                per_q[name] = item
            data[qid] = per_q
            if width == 8:
                pools[qid] = ([base.normalize_answer(c["answer"], "gsm8k") for c in paths],
                              base.normalize_answer(row["gold_answer"], "gsm8k"))
    return data, pools


def subset_stability(pools):
    """Conditional variability with fixed stored trajectories, no fresh model runs."""
    correct = {k: [0]*200 for k in (3, 4, 6)}
    for qid, (answers, gold) in pools.items():
        rng = random.Random(digest("gsm8k-sc42/" + qid))
        for i in range(200):
            draw = rng.sample(answers, 8)
            for k, counts in correct.items():
                votes = collections.Counter(a for a in draw[:k] if a)
                counts[i] += int(bool(votes) and votes.most_common(1)[0][0] == gold)
    return {f"sc{k}": dict(mean=statistics.mean(xs)/len(pools), sd=statistics.stdev(xs)/len(pools))
            for k, xs in correct.items()}


def replay_gsm8k(tag):
    rows = base.load_dataset_rows("gsm8k")
    source = {r["sample_id"]: r for r in rows}
    if len(source) != len(rows) or len(source) != base.EXPECTED["gsm8k"]:
        raise ValueError("GSM8K has missing or duplicate IDs")
    direct, _ = gsm8k_decisions(tag, "direct1", source)
    cot, _ = gsm8k_decisions(tag, "cot1", source)
    if direct.keys() != source.keys() or cot.keys() != source.keys():
        raise ValueError("Single-call outputs do not cover all GSM8K IDs")

    def report(label, subset, sc=None, pools=None):
        decisions = [dict(qid=q, methods={**direct[q], **cot[q], **(sc[q] if sc else {})})
                     for q in subset]
        n = len(decisions)
        if not n:
            raise ValueError("No archived SC8 predictions")
        metrics = paired_metrics(decisions, "cot1")
        for name, stats in metrics.items():
            times = [r["methods"][name]["observed_seconds"] for r in decisions]
            stats["amortized_seconds_per_q"] = (statistics.mean(times)
                                                 if all(t is not None for t in times) else None)
        summary = dict(model=tag, dataset="gsm8k", protocol="independent_baselines_v2",
                       reference="cot1", n=n, expected_full=len(source),
                       scope="full" if n == len(source) else "observed_subset",
                       selection="all IDs" if sc is None else "all saved SC8 IDs, not randomly sampled",
                       sc_prefixes="ordered SC8 candidates, no extra generation" if sc else None,
                       qids_hash=digest(dumps(list(subset))), methods=metrics)
        if pools:
            summary["conditional_random_subsets_200"] = subset_stability(pools)
            summary["sc8_vs_sc3"] = score([(r["methods"]["sc3"]["correct"], r["methods"]["sc8"]["correct"])
                                           for r in decisions])
        out = ROOT / tag / "gsm8k"
        save(out / f"decisions_{label}_{n}.json", decisions)
        save(out / f"summary_{label}_{n}.json", summary)
        print("[GSM8K]", label, n, {k: round(v["accuracy"], 5) for k, v in metrics.items()}, flush=True)

    report("singles", source)
    sc, pools = gsm8k_decisions(tag, "sc8", source)
    report("paired", [qid for qid in source if qid in sc], sc, pools)


def summarize(tag, ds, records, n):
    out = ROOT / tag / ds
    baseline = "1024" if tag in PAIRED else "initial3"
    decisions = []
    resamples = [0]*200
    for rec in records:
        methods, draws = replay(rec)
        gold = rec["gold"]
        for i, v in enumerate(draws):
            resamples[i] += int(v == gold)
        for name, d in methods.items():
            d["correct"] = d["answer"] == gold
            groups = rec["groups"]
            if tag in PAIRED:
                used = [g for g in groups if g["role"] == name]
            elif name.startswith("sc"):
                used = groups[3:3+math.ceil(d["paths"]/4)]
            else:
                used = groups[:3] if d["paths"] == 3 else groups[:6]
            d["prompt"] = sum(g["prompt_tokens"] for g in used)
            d["requests"] = len(used)
        decisions.append(dict(qid=rec["row"]["sample_id"], methods=methods))
    if len(decisions) != n or len({r["qid"] for r in decisions}) != n:
        raise RuntimeError("Refusing incomplete or duplicate report")
    summary = dict(model=tag, dataset=ds, n=n, expected_full=base.EXPECTED[ds],
                   scope="full" if n == base.EXPECTED[ds] else "pilot", protocol=PROTOCOL,
                   reference=baseline, scoring="explicit final or boxed; normalized exact match",
                   qids_hash=digest(dumps([x["qid"] for x in decisions])),
                   physical_pool=dict(mean_batch_amortized_seconds=statistics.mean(
                       r["batch_amortized_seconds"] for r in records),
                       generated_tokens=sum(p["tokens"] for r in records for g in r["groups"] for p in g["paths"]),
                       prompt_tokens=sum(g["prompt_tokens"] for r in records for g in r["groups"])),
                   methods={})
    summary["methods"] = paired_metrics(decisions, baseline)
    if tag in PAIRED:
        for role, metrics in summary["methods"].items():
            rates = [sum(g["paths"][0]["correct"] for r in records for g in r["groups"]
                         if g["role"] == role and g["seed"] == seed) / n for seed in INITIAL]
            metrics["single_path_by_seed"] = dict(zip(map(str, INITIAL), rates))
            metrics["single_path_mean"] = statistics.mean(rates)
            metrics["single_path_sd"] = statistics.stdev(rates)
    if tag not in PAIRED:
        import numpy as np
        dist = np.array(resamples, dtype=float)/n
        summary["guard_three_of_four_groups_200_replays"] = dict(
            mean=float(dist.mean()), sd=float(dist.std(ddof=1)), interval=np.quantile(dist,[.025,.975]).tolist())
        summary["guard_vs_merge"] = score([(r["methods"]["merge"]["correct"], r["methods"]["guard"]["correct"])
                                           for r in decisions])
        points = [summary["methods"][f"sc{k}"] for k in (1, 4, 6, 8, 12, 16)]
        x = [p["generated_tokens_per_q"] for p in points]
        y = [p["accuracy"] for p in points]
        guard = summary["methods"]["guard"]
        budget = guard["generated_tokens_per_q"]
        summary["sc_interpolated_at_guard_generated_budget"] = (
            float(np.interp(budget, x, y)) if x[0] <= budget <= x[-1] else None)
    save(out / f"decisions_{n}.json", decisions)
    save(out / f"summary_{n}.json", summary)
    print("[RESULT]", tag, ds, n, {k:round(v["accuracy"],4) for k,v in summary["methods"].items()}, flush=True)


def generate_batch(llm, tokenizer, tag, ds, batch, max_len, sampling):
    plan = specs(tag, ds)
    requests, params, hashes = [], [], []
    for row in batch:
        prompt = base.build_prompt(row, ds, "cot")
        ids = tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                                            tokenize=True, add_generation_prompt=True)
        if not isinstance(ids, (list, tuple)):
            ids = ids["input_ids"]
        if not ids or not isinstance(ids[0], int) or len(ids) + max(s[-1] for s in plan) > max_len:
            raise ValueError(f"Invalid or oversized prompt: {row['sample_id']}")
        hashes.append(digest(dumps(ids)))
        for role, seed, n, temp, top_p, cap in plan:
            requests.append({"prompt_token_ids":list(ids)})
            params.append(sampling(n=n, temperature=temp, top_p=top_p, max_tokens=cap, seed=seed))
    start = time.monotonic()
    replies = llm.generate(requests, sampling_params=params, use_tqdm=False)
    elapsed = time.monotonic() - start
    if len(replies) != len(requests):
        raise RuntimeError("Missing vLLM replies")
    for req, reply in zip(requests, replies):
        if list(reply.prompt_token_ids) != req["prompt_token_ids"]:
            raise RuntimeError("vLLM prompt order mismatch")
    result_rows = []
    for i, row in enumerate(batch):
        replies_i = replies[i*len(plan):(i+1)*len(plan)]
        r = make_record(tag, ds, row, plan, replies_i, hashes[i])
        r.update(batch_seconds=elapsed, batch_questions=len(batch),
                 batch_amortized_seconds=elapsed/len(batch), max_model_len=max_len)
        result_rows.append(r)
    return result_rows


def checkpoint(tag, ds, row):
    return ROOT / tag / ds / "raw" / (digest(row["sample_id"]) + ".json")


def run(args):
    tag = args.tag
    tagdir = ROOT / tag
    tagdir.mkdir(parents=True, exist_ok=True)
    with (ROOT / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, tag, tagdir)


def run_locked(args, tag, tagdir):
    pilot = getattr(args, "ds14b_pilot", False)
    if pilot and tag != "ds14b":
        raise ValueError("--ds14b-pilot requires --tag ds14b")
    if pilot and (args.replace_pid is not None or getattr(args, "replace_engine_pid", None) is not None):
        raise ValueError("DS14B pilot cannot interrupt running jobs")
    inventory_only = (tag == "ds14b" and not pilot) or args.inventory
    limit = args.limit if args.limit is not None else (50 if tag in PAIRED else 100)
    if limit < 0 or args.batch < 1:
        raise ValueError("Invalid limit or batch")
    model_dir = Path("/root/autodl-tmp/models") / MODELS[tag]
    data = {}
    if pilot:
        # Existing independent predictions are processed first, even on a CPU-only host.
        try:
            replay_gsm8k(tag)
        except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError, AttributeError) as exc:
            print("[GSM8K WARNING] Replay incomplete:", repr(exc), flush=True)
    if not inventory_only:
        for ds in (["math500"] if tag in PAIRED else CAP):
            data[ds] = select(base.load_dataset_rows(ds), ds, limit)
        if not args.replay:
            if not (model_dir / "config.json").is_file():
                raise FileNotFoundError(model_dir)
            import vllm
            from vllm import LLM, SamplingParams
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            tok.apply_chat_template([{"role": "user", "content": "Test"}], tokenize=True, add_generation_prompt=True)
            print("[PREFLIGHT]", vllm.__version__, model_dir, flush=True)
    engine = getattr(args, "replace_engine_pid", None)
    if engine is not None and args.replace_pid is None:
        raise ValueError("--replace-engine-pid requires --replace-pid")
    if args.replay and args.replace_pid is not None:
        raise ValueError("Offline replay cannot stop a live job")
    if args.replace_pid is not None or not (args.replay or inventory_only):
        handoff(tag, args.replace_pid, engine)
    if not pilot:
        old_summary(tag)
    if inventory_only:
        print("[INVENTORY COMPLETE] No new model loaded.", flush=True)
        return
    max_len = 12288 if tag in PAIRED else 4096
    gpu_util = .78 if tag == "ds14b" else .60
    model = None
    for ds, rows in data.items():
        manifest = dict(tag=tag, protocol=PROTOCOL, dataset=ds,
                        sampling=specs(tag, ds), qids=[r["sample_id"] for r in rows],
                        row_hash=digest(dumps(rows)), model_dir=str(model_dir),
                        runner_hash=digest(Path(__file__).read_text()))
        manifest_path = tagdir / ds / f"selection_{len(rows)}.json"
        if manifest_path.exists() and not args.replay:
            old = json.loads(manifest_path.read_text())
            if old["row_hash"] != manifest["row_hash"] or old["qids"] != manifest["qids"]:
                raise RuntimeError("Dataset or selection changed")
        if not args.replay:
            save(manifest_path, manifest)
    # Cover every dataset before expanding. A smaller pilot is never labeled full.
    milestones = {8, 20, 50} if pilot else {8, 50, 100}
    stages = sorted(milestones | {len(rows) for rows in data.values()})
    for size in stages:
        for ds, rows in data.items():
            if size > len(rows):
                continue
            chosen = rows[:size]
            n = len(chosen)
            pending = []
            for row in chosen:
                p = checkpoint(tag, ds, row)
                if p.is_file():
                    validate(json.loads(p.read_text()), tag, ds, row)
                else:
                    pending.append(row)
            if args.replay and pending:
                print("[INCOMPLETE]", tag, ds, n, "missing", len(pending), flush=True)
                continue
            if pending and model is None:
                print("[LOAD]", tag, "context", max_len, flush=True)
                model = LLM(model=str(model_dir), tensor_parallel_size=1, max_model_len=max_len,
                            gpu_memory_utilization=gpu_util, dtype="auto", enforce_eager=True,
                            trust_remote_code=True)
                tokenizer = tok
                save(tagdir / "runtime.json", dict(vllm=vllm.__version__, max_model_len=max_len,
                     model_config_hash=digest((model_dir / "config.json").read_text()),
                     batch=args.batch, model_path=str(model_dir), gpu_memory_utilization=gpu_util))
            for start in range(0, len(pending), args.batch):
                batch = pending[start:start+args.batch]
                print("[GENERATE]", tag, ds, "stage", n, "batch", len(batch), flush=True)
                new = generate_batch(model, tokenizer, tag, ds, batch, max_len, SamplingParams)
                for r, row in zip(new, batch):
                    validate(r, tag, ds, row)
                    save(checkpoint(tag, ds, row), r)
                done = n - len(pending) + start + len(batch)
                print(f"[PROGRESS] {tag}/{ds} {done}/{n} batch_seconds={new[0]['batch_seconds']:.2f}", flush=True)
            records = [json.loads(checkpoint(tag, ds, r).read_text()) for r in chosen]
            summarize(tag, ds, records, n)
            del records
    print("[REPLAY END]" if args.replay else "[PLAN COMPLETE]", tag, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", choices=MODELS, required=True)
    parser.add_argument("--ds14b-pilot", action="store_true",
                        help="opt in to GSM8K offline replay and the paired DS14B MATH500 pilot")
    parser.add_argument("--limit", type=int, help="per dataset, 0 for full; default 100 Qwen or 50 DeepSeek")
    parser.add_argument("--batch", type=int, default=2, help="questions per batch")
    parser.add_argument("--replace-pid", type=int, help="TERM only the verified original full matrix PID")
    parser.add_argument("--replace-engine-pid", type=int,
                        help="also retire this verified EngineCore (TERM then KILL after 12s)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--replay", action="store_true", help="read existing checkpoints without GPU")
    action.add_argument("--inventory", action="store_true", help="summarize old outputs only")
    run(parser.parse_args())
