"""CPU-only tests of the ACL queue and v2 prediction contract, never benchmark data."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts import run_acl_shared as m

b = m.base


class Engine:
    def __init__(self):
        self.calls = []
        self.beams = 0

    def generate(self, prompts, params, use_tqdm=False):
        out = []
        for prompt in prompts:
            self.calls.append((prompt, getattr(params, "seed", None)))
            samples = [NS(text="1" if hasattr(params, "logprobs") else "Final Answer: 7",
                          token_ids=[8], finish_reason="stop", cumulative_logprob=-1)
                       for _ in range(getattr(params, "n", 1))]
            out.append(NS(outputs=samples, prompt_token_ids=[2,3]))
        return out

    def get_tokenizer(self):
        return NS(encode=lambda _: [101,102], eos_token_id=99,
                  decode=lambda ids, **kw: "Final Answer: 7" if ids==[77,99] else "WRONG PREFIX")
    def beam_search(self, prompts, params):
        assert params.beam_width == 4
        self.beams += len(prompts)
        return [NS(sequences=[NS(tokens=p["prompt_token_ids"]+[77,99],cum_logprob=-1)]) for p in prompts]


class Matrix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        before = os.getcwd()
        self.addCleanup(os.chdir,before)
        os.chdir(tmp.name)
        self.engine = Engine()
        self.data = [dict(sample_id=str(i), question=f"Problem {i}",context="",gold_answer="7")
                     for i in range(10)]
        for ctx in (patch.dict(sys.modules,{"vllm": NS(SamplingParams=NS),
                                            "vllm.sampling_params": NS(BeamSearchParams=NS)}),
                    patch.dict(b.EXPECTED, {k:10 for k in m.DATASETS}),
                    patch.object(b, "load_dataset_rows",side_effect=lambda ds: self.data[:]),
                    patch.object(m, "load_matrix_model",return_value=self.engine),
                    redirect_stdout(io.StringIO())):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__,None,None,None)

    def test_full_and_second_pass(self):
        for tag in m.MODELS:
            m.run_matrix(tag)
            report = json.loads((m.MATRIX/tag/"status.json").read_text())
            self.assertEqual((report["complete"],report["total"]),(35,35))
            for ds in m.DATASETS:
                for method in m.METHODS:
                    d = m.MATRIX/tag/ds
                    self.assertTrue((d/f"{method}_8.json").exists())
                    s = json.loads((d/f"{method}_10.json").read_text())
                    self.assertEqual(s["scope"],"full")
                    self.assertIn("paired_vs_cot1",s)
                    self.assertEqual(s["total_verifier_completions"],80 if method=="bon8" else 0)
                    actual = b.read_jsonl(b.output_path(tag,ds,method))
                    self.assertEqual(len({r["sample_id"] for r in actual}),10)
                    if method=="beam4":
                        self.assertEqual(actual[0]["candidates"][0]["text"],"Final Answer: 7")
                        self.assertEqual(actual[0]["generated_tokens"],2)
            with patch.object(m,"load_matrix_model",side_effect=AssertionError):
                m.run_matrix(tag)
        self.assertEqual(self.engine.beams,4*7*10)
        self.assertEqual(len(self.engine.calls),4*7*10*(4+8))

    def test_resume_missing_metric_and_torn_tail(self):
        tag,ds,method = "ds14b","gsm8k","sc8"
        rows = self.data
        b.run_method(self.engine,rows[:3],ds,tag,method,cache={})
        path = b.output_path(tag,ds,method)
        with path.open("ab") as f:
            f.write(b'{"torn":')
        old = path.read_bytes()
        with self.assertRaises(ValueError):
            b.scan_predictions(rows,tag,ds,method)
        self.assertEqual(old,path.read_bytes())
        m.run_matrix(tag)
        self.assertEqual(old,next(path.parent.glob("*.bak")).read_bytes())
        self.assertEqual(len(b.read_jsonl(path)),10)
        self.assertEqual(len(self.engine.calls),7*10*12)
        b.metric_path(tag,ds,method).unlink()
        with patch.object(m,"load_matrix_model",side_effect=AssertionError):
            m.run_matrix(tag)
        self.assertTrue(b.metric_path(tag,ds,method).is_file())

    def test_failure_isolated_and_not_counted(self):
        tag = "ds7b"
        key = (tag,"svamp","cot1")
        b.run_method(self.engine,self.data[:1],key[1],tag,key[2],cache={})
        p = b.output_path(*key)
        raw = p.read_bytes()*2
        p.write_bytes(raw)
        with self.assertRaisesRegex(RuntimeError, "Incomplete matrix"):
            m.run_matrix(tag)
        self.assertEqual(raw,p.read_bytes())
        self.assertEqual(json.loads((m.MATRIX/tag/"status.json").read_text())["complete"],34)
        self.assertFalse(b.metric_path(*key).exists())

    def test_no_repair_of_corrupt_interior(self):
        key = ("ds7b","gsm8k","direct1")
        path = b.output_path(*key)
        path.parent.mkdir(parents=True)
        old = b'{"bad":\n{"another":true}\n'
        path.write_bytes(old)
        with self.assertRaises(ValueError):
            b.scan_predictions(self.data,*key,repair=True)
        self.assertEqual(path.read_bytes(),old)

    def test_wait_and_queue_lock(self):
        m.MATRIX.mkdir(parents=True)
        with (m.MATRIX/"queue.lock").open("a") as fd, patch.object(m,"run_matrix") as run:
            m.fcntl.flock(fd,m.fcntl.LOCK_EX)
            m.queue_matrix("ds7b")
            run.assert_not_called()
        frames = [[(101,["/usr/bin/python","-u","scripts/run_acl_shared.py"])],
                  [(102,["VLLM::EngineCore"])],[]]
        with patch.object(m,"running",side_effect=frames), patch.object(m.time,"sleep") as sleep, \
                patch.object(m,"run_matrix") as run, patch.object(m.os,"kill") as signal:
            m.queue_matrix("qwen7b")
            self.assertEqual(sleep.call_count,2)
            signal.assert_not_called()
            run.assert_called_once_with("qwen7b")

    def test_esc_replays_only_saved_paths(self):
        paths = [dict(normalized_answer=a, tokens=3, finish_reason="stop")
                 for a in ["4","4","","7","7","7","7","7"]]
        rec = dict(candidates=paths,normalized_prediction="7",correct=True,prompt_tokens=8)
        m.esc_replay("ds7b","svamp",1,[rec],self.data[:1])
        info = json.loads((m.MATRIX/"ds7b/svamp/offline_esc_1.json").read_text())
        self.assertEqual(info["scope"],"pilot")
        self.assertEqual(info["methods"]["esc_w2"]["broken"],1)
        self.assertEqual(info["methods"]["esc_w3"]["generated_tokens_per_q"],18)
        self.assertEqual(info["methods"]["sc8"]["paths_per_q"],8)
        self.assertFalse(self.engine.calls)

    def test_old_beam_api(self):
        self.engine.beam_search = None
        b.run_method(self.engine,self.data[:1],"svamp","qwen3b","beam4",cache={})
        path = b.output_path("qwen3b","svamp","beam4")
        self.assertEqual(b.read_jsonl(path)[0]["beam_api"],"sampling_params")

    def test_active_cells_never_write_full_results(self):
        b.run_method(self.engine,self.data[:3],"mathqa","ds7b","sc8",cache={})
        self.assertFalse(b.metric_path("ds7b","mathqa","sc8").exists())
        with self.assertRaises(ValueError):
            b.finish_cell([], self.data[:3],"mathqa","ds7b","sc8")
