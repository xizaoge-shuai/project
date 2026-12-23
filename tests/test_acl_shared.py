import json
import os
import subprocess
import sys
from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from scripts import run_acl_shared as m


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return [1, 2, len(messages[0]["content"])]


class FakeLLM:
    def generate(self, requests, sampling_params, use_tqdm):
        return [NS(prompt_token_ids=r["prompt_token_ids"],
                   outputs=[NS(index=i, text="Final Answer: 7", token_ids=[1, 2], finish_reason="stop")
                            for i in range(p.n)])
                for r, p in zip(requests, sampling_params)]


def rows(n):
    return [dict(sample_id=f"q{i}", question="Q" * (i+1), gold_answer="7") for i in range(n)]


class TestShared(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(tmp.name)

    def records(self, tag="qwen3b", ds="gsm8k"):
        return m.generate_batch(FakeLLM(), Tokenizer(), tag, ds, rows(2), 12288, NS)

    def test_handoff(self):
        runner = (101, None, ("100", Path.cwd(), m.matrix_args("qwen3b")), 10)
        core = (102, None, ("200", Path.cwd(), ["VLLM::EngineCore"]), 101)
        with patch.object(m, "pin_target", side_effect=[runner, core]), patch.object(m, "send_target") as send:
            with self.assertRaises(RuntimeError):
                m.handoff("qwen7b", 101, 102)
            send.assert_not_called()
        with patch.object(m, "pin_target", side_effect=[runner, core]), patch.object(m, "send_target") as send, \
                patch.object(m, "running", return_value=[]), patch.object(m, "wait_gone", side_effect=[True, False, True]):
            m.handoff("qwen3b", 101, 102)
            self.assertEqual([c.args for c in send.call_args_list],
                             [(runner, m.signal.SIGTERM), (core, m.signal.SIGTERM), (core, m.signal.SIGKILL)])

    def test_orphan_from_prior_handoff(self):
        log = Path("outputs/logs/acl_shared_v1/qwen3b.log")
        log.parent.mkdir(parents=True)
        log.write_text("[HANDOFF] stopping previous matrix qwen3b 101\n[WAIT] existing runner/engine [102]\n")
        self.assertTrue(m.prior_orphan("qwen3b", 101, 102, 1))
        self.assertFalse(m.prior_orphan("qwen3b", 101, 103, 1))
        self.assertFalse(m.prior_orphan("qwen3b", 100, 102, 1))
        self.assertFalse(m.prior_orphan("qwen3b", 101, 102, 22))
        core = (102, None, ("200", Path.cwd(), ["VLLM::EngineCore"]), 1)
        with patch.object(m, "pin_target", side_effect=[None, core]), patch.object(m, "send_target") as send, \
                patch.object(m, "running", return_value=[]), patch.object(m, "wait_gone", return_value=True):
            m.handoff("qwen3b", 101, 102)
            send.assert_called_once_with(core, m.signal.SIGTERM)

    def test_refuse_foreign_core_before_touching_parent(self):
        runner = (101, None, ("100", Path.cwd(), m.matrix_args("qwen3b")), 10)
        for name, parent in [("VLLM::Worker", 101), ("VLLM::EngineCore", 108)]:
            core = (102, None, ("200", Path.cwd(), [name]), parent)
            with patch.object(m, "pin_target", side_effect=[runner, core]), patch.object(m, "send_target") as send:
                with self.assertRaises(RuntimeError):
                    m.handoff("qwen3b", 101, 102)
                send.assert_not_called()
        with self.assertRaises(ValueError):
            m.handoff("ds14b", None, 102)

    def test_no_escalation_after_pid_reuse(self):
        core = (102, None, ("200", Path.cwd(), ["VLLM::EngineCore"]), 1)
        with patch.object(m, "proc_info", return_value=(("300", Path.cwd(), ["VLLM::EngineCore"]), 1)), \
                patch.object(m.os, "kill") as kill:
            with self.assertRaises(RuntimeError):
                m.send_target(core, m.signal.SIGKILL)
            kill.assert_not_called()

    def test_wait_during_teardown(self):
        # Wait for exec to finish populating /proc/PID/cmdline before pinning.
        cmd = [sys.executable, "-u", "-c", "import time; print('ready'); time.sleep(30)"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as child, ExitStack() as stack:
            try:
                self.assertEqual(child.stdout.readline(), b"ready\n")
                pinned = m.pin_target(stack, child.pid)
                self.assertFalse(m.wait_gone(pinned, 0))
                self.assertTrue(m.send_target(pinned, m.signal.SIGTERM))
                self.assertTrue(m.wait_gone(pinned, 2))
                self.assertFalse(m.send_target(pinned, m.signal.SIGKILL))
            finally:
                child.kill()

    def test_fallback_wait_handles_empty_argv(self):
        core = (102, None, ("200", Path.cwd(), ["VLLM::EngineCore"]), 1)
        with patch.object(m, "proc_info", side_effect=[(("200", Path.cwd(), [""]), 1), None]), \
                patch.object(m.time, "sleep"):
            self.assertTrue(m.wait_gone(core, 1))

    def test_gone_ignores_stale_pid(self):
        with patch.object(m, "pin_target", return_value=None), patch.object(m, "running", return_value=[]), \
                patch.object(m, "send_target") as send:
            m.handoff("qwen3b", 101, 102)
            send.assert_not_called()

    def test_no_engine_when_matrix_survives(self):
        runner = (101, None, ("100", Path.cwd(), m.matrix_args("qwen3b")), 10)
        core = (102, None, ("200", Path.cwd(), ["VLLM::EngineCore"]), 101)
        with patch.object(m, "pin_target", side_effect=[runner, core]), patch.object(m, "send_target") as send, \
                patch.object(m, "wait_gone", return_value=False):
            with self.assertRaises(RuntimeError):
                m.handoff("qwen3b", 101, 102)
            send.assert_called_once_with(runner, m.signal.SIGTERM)

    def test_paired_cap(self):
        recs = self.records("ds7b","math500")
        a,b = recs[0]["groups"][:3], recs[0]["groups"][3:]
        self.assertEqual([x["seed"] for x in a], [x["seed"] for x in b])
        self.assertEqual([x["max_tokens"] for x in a+b], [1024]*3+[8192]*3)
        m.summarize("ds7b","math500",recs,2)
        res = json.loads((m.ROOT/"ds7b/math500/summary_2.json").read_text())
        self.assertEqual(res["methods"]["8192"]["paths_per_q"],3)
        self.assertEqual(res["methods"]["8192"]["mcnemar_p"],1)

    def test_ds14b_opt_in_and_resume(self):
        args = NS(tag="ds14b", inventory=False, replay=False, limit=50, batch=1, replace_pid=None)
        with patch.object(m.base, "load_dataset_rows", side_effect=AssertionError):
            m.run(args)
        self.assertTrue((m.ROOT/"ds14b/old_inventory.json").exists())
        args.ds14b_pilot = True
        args.replay = True
        self.assertEqual(m.specs("ds14b","math500"), m.specs("ds7b","math500"))
        data = rows(60)
        chosen = m.select(data, "math500", 50)
        recs = m.generate_batch(FakeLLM(),Tokenizer(),"ds14b","math500",chosen,12288,NS)
        for rec in recs:
            m.save(m.checkpoint("ds14b","math500",rec["row"]),rec)
        with patch.object(m.base, "load_dataset_rows", return_value=data), patch.object(m,"replay_gsm8k"):
            m.run(args)
        for n in (8, 20, 50):
            s = json.loads((m.ROOT/f"ds14b/math500/summary_{n}.json").read_text())
            self.assertEqual(s["qids_hash"],m.digest(m.dumps([r["sample_id"] for r in chosen[:n]])))
            self.assertEqual(s["methods"]["8192"]["single_path_sd"],0)
            self.assertEqual(s["methods"]["1024"]["paths_per_q"],3)
            self.assertEqual(s["reference"],"1024")
            self.assertEqual(s["scope"],"pilot")
        args.replace_pid = 123
        with self.assertRaises(ValueError):
            m.run(args)

    def test_old_ds14b_gsm8k_pair_by_id(self):
        data = rows(3)
        for method in ("direct1","cot1","sc8"):
            path = m.base.output_path("ds14b","gsm8k",method)
            width = 8 if method == "sc8" else 1
            for row in (data[2:] if width == 8 else data):
                ans = "0" if method=="cot1" and row["sample_id"]=="q2" else "7"
                choices = [dict(answer=ans, tokens=5, finish_reason="stop") for _ in range(width)]
                if width == 8:
                    choices[0]["answer"] = "0"
                m.base.write_jsonl(path,[dict(**row, method=method, model="ds14b",dataset="gsm8k",
                    total_generated_tokens=width*5,candidates=choices,elapsed_seconds=4,
                    correct=ans=="7",normalized_prediction=ans)])
        old = path.read_bytes()
        with patch.object(m.base, "load_dataset_rows", return_value=data), patch.dict(m.base.EXPECTED,gsm8k=3):
            m.replay_gsm8k("ds14b")
            self.assertEqual(old,path.read_bytes())
            out = m.ROOT/"ds14b/gsm8k"
            s = json.loads((out/"summary_paired_1.json").read_text())
            self.assertEqual(s["scope"],"observed_subset")
            self.assertEqual(s["methods"]["cot1"]["accuracy"],0)
            self.assertEqual(s["methods"]["sc1"]["accuracy"],0)
            self.assertEqual(s["methods"]["sc8"]["fixed"],1)
            self.assertEqual(s["methods"]["sc4"]["generated_tokens_per_q"],20)
            self.assertIsNone(s["methods"]["sc4"]["amortized_seconds_per_q"])
            self.assertEqual(s["methods"]["sc8"]["amortized_seconds_per_q"],4)
            self.assertEqual(s["conditional_random_subsets_200"]["sc3"]["mean"],1)
            self.assertTrue((out/"summary_singles_3.json").is_file())
            path.write_bytes(old+old)
            with self.assertRaisesRegex(ValueError,"duplicate"):
                m.replay_gsm8k("ds14b")

    def test_deterministic_and_complete(self):
        self.assertEqual(m.select(rows(200),"svamp",8),m.select(rows(200)[::-1],"svamp",100)[:8])
        with self.assertRaises(ValueError):
            m.select(rows(1)*2,"svamp",1)
        recs = self.records()
        rec = recs[0]
        m.validate(rec,"qwen3b","gsm8k",rows(1)[0])
        self.assertEqual(sum(len(g["paths"]) for g in rec["groups"]),19)
        m.summarize("qwen3b","gsm8k",recs,2)
        summary = json.loads((m.ROOT/"qwen3b/gsm8k/summary_2.json").read_text())
        self.assertEqual(summary["methods"]["guard"]["paths_per_q"],3)
        self.assertEqual(summary["methods"]["sc16"]["generated_tokens_per_q"],32)
        self.assertEqual(summary["methods"]["sc6"]["replay_requests_per_q"],2)
        self.assertEqual(summary["scope"],"pilot")
        with self.assertRaises(RuntimeError):
            m.summarize("qwen3b","gsm8k",recs,4)
        rec["groups"][0]["paths"] = []
        with self.assertRaises(ValueError):
            m.validate(rec, "qwen3b","gsm8k",rows(1)[0])

    def test_disagreement_and_tie(self):
        rec = self.records()[0]
        rec["groups"][0]["paths"][0]["answer"]="4"
        rec["groups"][1]["paths"][0]["answer"]="4"
        methods, draws = m.replay(rec)
        self.assertEqual(methods["guard"]["paths"],15)
        self.assertEqual(methods["guard"]["answer"],"7")
        self.assertEqual(len(draws),200)
        self.assertEqual(draws, m.replay(rec)[1])
        for g in rec["groups"][3:]:
            for p in g["paths"][:2]:
                p["answer"]="4"
        self.assertEqual(m.replay(rec)[0]["guard"]["answer"],"4")

    def test_answer(self):
        self.assertEqual(m.extract("work so far 12","gsm8k"),"")
        self.assertEqual(m.extract("Final Answer: 0","gsm8k"),"0")
        self.assertEqual(m.extract("Final Answer: **(B)**","mathqa"),"b")
        self.assertEqual(m.extract(r"\boxed{\frac{1}{2}}","math500"),r"\frac{1}{2}")
        self.assertEqual(m.extract("<think>Final Answer: 3</think>later 8","gsm8k"),"")
        self.assertEqual(m.extract("Final Answer: 100","gsm8k"),"100")

    def test_read_only_partial(self):
        p=m.base.output_path("qwen3b","gsm8k","cot1")
        p.parent.mkdir(parents=True)
        p.write_bytes(b'{"sample_id":')
        m.old_summary("qwen3b")
        self.assertIsNone(json.loads((m.ROOT/"qwen3b/old_inventory.json").read_text())["gsm8k_cot1"]["accuracy"])
        self.assertEqual(p.read_bytes(),b'{"sample_id":')

    def test_resume(self):
        with patch.object(m.base, "load_dataset_rows", return_value=rows(2)):
            for r in self.records("ds7b","math500"):
                m.save(m.checkpoint("ds7b","math500",r["row"]), r)
            args=NS(tag="ds7b",inventory=False,replay=True,limit=2,batch=1,replace_pid=None)
            m.run(args)
            self.assertTrue((m.ROOT/"ds7b/math500/summary_2.json").is_file())

    def test_statistics(self):
        score=m.score([(False,True)]*8+[(True,False)]+[(True,True)]*291)
        self.assertAlmostEqual(score["mcnemar_p"],.0390625)
        self.assertEqual(score["fixed"],8)
        self.assertEqual(score["broken"],1)
