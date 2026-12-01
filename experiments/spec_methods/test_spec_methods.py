"""CPU-only checks for the sweep's bookkeeping (no vLLM/GPU needed)."""

import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import analyze
import bench
from grid import GRID, resolve


def write_run(root, config, c, *, status="complete", tps=100.0, accepted=0, drafts=0, k=0,
              method="none", tokens=None, per_request=True):
    run = root / config / f"c{c}"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({
        "config_id": config, "method": method, "drafter": None, "k": k, "spec": None,
        "concurrency": c, "gpu": "H100", "vllm_version": "0.22.0"}))
    (run / "status.json").write_text(json.dumps({"status": status, "traceback": "Traceback\nValueError: boom\n"}))
    if status != "complete":
        return
    reqs, n_req, out = [], 4, 100
    for i in range(n_req):
        share = {"drafts": drafts // n_req, "draft_tokens": drafts * k // n_req,
                 "accepted": accepted // n_req, "per_pos": []} if per_request and c == 1 and drafts else None
        reqs.append({"index": i, "prompt_id": f"p{i}", "instance_id": f"i{i}", "repo": "r",
                     "prompt_tokens": 500, "output_tokens": out, "finish_reason": "length",
                     "latency_s": out / tps * c, "ttft_s": 0.05, "spec": share,
                     "token_ids": tokens or list(range(out))})
    (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    (run / "summary.json").write_text(json.dumps({
        "wall_seconds": n_req * out / tps, "num_requests": n_req, "output_tokens": n_req * out,
        "spec_totals": {"drafts": drafts, "draft_tokens": drafts * k, "accepted": accepted,
                        "per_pos": [accepted // 2, accepted - accepted // 2] if drafts else []}}))


class AnalyzeTests(unittest.TestCase):
    def campaign(self, root):
        write_run(root, "baseline", 1, tps=100)
        write_run(root, "baseline", 8, tps=600)
        write_run(root, "eagle3_redhat_k3", 1, tps=220, accepted=200, drafts=100, k=3, method="eagle3")
        write_run(root, "eagle3_redhat_k3", 8, tps=900, accepted=200, drafts=100, k=3, method="eagle3")
        write_run(root, "dflash_redhat_k15", 1, status="failed", method="dflash", k=15)

    def test_speedup_acceptance_and_csvs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.campaign(root)
            runs, requests = analyze.load(root)
            analyze.add_comparisons(runs, requests)
            row = next(r for r in runs if r["config_id"] == "eagle3_redhat_k3" and r["concurrency"] == 1)
            self.assertAlmostEqual(row["speedup_tok_per_s"], 2.2)
            self.assertAlmostEqual(row["mean_acceptance_length"], 3.0)
            self.assertAlmostEqual(row["draft_acceptance_rate"], 200 / 300)
            self.assertEqual(row["greedy_exact_match_frac"], 1.0)
            issues, _ = analyze.sanity(runs, requests)
            self.assertEqual(len(issues), 1)  # only the failed dflash run
            self.assertIn("ValueError: boom", issues[0])
            analyze.write_csv(root / "runs.csv", runs)
            with (root / "runs.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 5)

    def test_flags_implausible_speedup_and_output_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_run(root, "baseline", 1, tps=100)
            # 4x faster with acceptance length 1.5 is impossible; outputs also diverge.
            write_run(root, "ngram_k2_n1-3", 1, tps=400, accepted=50, drafts=100, k=2,
                      method="ngram", tokens=[7] * 100)
            runs, requests = analyze.load(root)
            analyze.add_comparisons(runs, requests)
            issues, _ = analyze.sanity(runs, requests)
            text = " ".join(issues)
            self.assertIn("physically implausible", text)
            self.assertIn("greedy outputs match", text)

    def test_per_request_counters_must_reconcile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_run(root, "baseline", 1)
            write_run(root, "eagle3_redhat_k3", 1, tps=150, accepted=201, drafts=100, k=3, method="eagle3")
            runs, requests = analyze.load(root)
            analyze.add_comparisons(runs, requests)
            issues, _ = analyze.sanity(runs, requests)
            self.assertTrue(any("reconcile" in i for i in issues))


class FakeEngine:
    """Emits 1 token per step per request; counts spec drafts like vLLM would."""

    def __init__(self, metrics, length=3):
        self.metrics, self.length, self.live, self.max_live = metrics, length, {}, 0

    def add_request(self, request_id, prompt, params):
        self.live[request_id] = 0
        self.max_live = max(self.max_live, len(self.live))

    def step(self):
        outs = []
        for rid in list(self.live):
            self.live[rid] += 1
            self.metrics["drafts"] += 1
            self.metrics["accepted"] += 2
            finished = self.live[rid] == self.length
            outs.append(SimpleNamespace(request_id=rid, finished=finished, outputs=[
                SimpleNamespace(token_ids=[self.live[rid]], finish_reason="length" if finished else None)]))
            if finished:
                del self.live[rid]
        return outs


class FakeLLM:
    def __init__(self):
        self.counts = {"drafts": 0, "accepted": 0}
        self.llm_engine = FakeEngine(self.counts)

    def get_metrics(self):
        return [SimpleNamespace(name="vllm:spec_decode_num_drafts", value=self.counts["drafts"]),
                SimpleNamespace(name="vllm:spec_decode_num_accepted_tokens_total", value=self.counts["accepted"]),
                SimpleNamespace(name="vllm:spec_decode_num_draft_tokens", value=self.counts["drafts"] * 3),
                SimpleNamespace(name="vllm:spec_decode_num_accepted_tokens_per_pos", values=[1, 1])]


def prompts(n):
    return [{"index": i, "prompt_id": f"p{i}", "instance_id": f"i{i}", "repo": "r",
             "length": 10, "prompt_token_ids": [1] * 10} for i in range(n)]


class DriveTests(unittest.TestCase):
    def test_keeps_concurrency_and_attributes_counters_per_request(self):
        llm = FakeLLM()
        done = bench.drive(llm, prompts(5), 1, None, "t", True)
        self.assertEqual(llm.llm_engine.max_live, 1)
        self.assertEqual([r["token_ids"] for r in done], [[1, 2, 3]] * 5)
        self.assertTrue(all(r["spec"]["drafts"] == 3 and r["spec"]["accepted"] == 6 for r in done))

    def test_closed_loop_fills_to_concurrency(self):
        llm = FakeLLM()
        done = bench.drive(llm, prompts(10), 4, None, "t", False)
        self.assertEqual(llm.llm_engine.max_live, 4)
        self.assertEqual(len(done), 10)
        self.assertTrue(all(r["first_token"] <= r["end"] for r in done))


class GridTests(unittest.TestCase):
    def test_grid_resolves_and_is_well_formed(self):
        paths = {"qwen3_0p6b": "/m/draft", "redhat_eagle3": "/m/e3", "angelslim_eagle3": "/m/a",
                 "redhat_peagle": "/m/p", "redhat_dflash": "/m/d", "tengyunw_eagle": "/m/t"}
        for cid, entry in GRID.items():
            spec = resolve(entry["spec"], paths)
            if spec:
                self.assertEqual(spec["num_speculative_tokens"], entry["k"], cid)
                self.assertFalse(str(spec.get("model", "")).startswith("@"), cid)
        self.assertIsNone(GRID["baseline"]["spec"])
        self.assertTrue(GRID["mtp_k1"]["note"].startswith("SKIP"))
        self.assertTrue(GRID["peagle_redhat_k7"]["spec"]["parallel_drafting"])


if __name__ == "__main__":
    unittest.main()
