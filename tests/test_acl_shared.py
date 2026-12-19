import json
import os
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
        i = os.getpid()+123
        args = ("/usr/bin/python -u scripts/run_independent_baselines_v2.py --model-tag qwen3b "
                "--model-path /root/autodl-tmp/models/Qwen2.5-3B-Instruct --datasets gsm8k svamp asdiv "
                "math500 mathqa bbh_logical5 bbh_formal --methods direct1 cot1 sc8 bon8 beam4 "
                "--max-model-len 4096 --gpu-memory-utilization 0.60 --batch-direct 8").split()
        with patch.object(m, "running", return_value=[(i,args)]), patch.object(m.os, "kill") as kill:
            with self.assertRaises(RuntimeError):
                m.handoff("qwen7b", i)
            kill.assert_not_called()
        with patch.object(m, "running", side_effect=[[(i,args)], []]), patch.object(m.os, "kill") as kill, \
                patch.object(Path, "resolve", return_value=Path.cwd()):
            m.handoff("qwen3b", i)
            kill.assert_called_once_with(i, m.signal.SIGTERM)

    def test_paired_cap(self):
        recs = self.records("ds7b","math500")
        a,b = recs[0]["groups"][:3], recs[0]["groups"][3:]
        self.assertEqual([x["seed"] for x in a], [x["seed"] for x in b])
        self.assertEqual([x["max_tokens"] for x in a+b], [1024]*3+[8192]*3)
        m.summarize("ds7b","math500",recs,2)
        res = json.loads((m.ROOT/"ds7b/math500/summary_2.json").read_text())
        self.assertEqual(res["methods"]["8192"]["paths_per_q"],3)
        self.assertEqual(res["methods"]["8192"]["mcnemar_p"],1)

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
