"""CPU checks for the AdaSpec K-grid policies."""

import json
from pathlib import Path
import tempfile
import unittest

import adaspec_analyze as aa
from adaspec_sweep import buckets, engine_ids, requests_for


def cell(root, drafter, k, bucket, c, tps):
    d = root / f"{drafter}_k{k}" / f"{bucket}_c{c}"
    d.mkdir(parents=True)
    (d / "requests.jsonl").write_text(json.dumps({"output_tokens": 100, "latency_s": 1.0, "ttft_s": 0.1}) + "\n")
    (d / "summary.json").write_text(json.dumps({
        "drafter": drafter, "k": k, "bucket": bucket, "concurrency": c, "num_requests": 1,
        "prompt_tokens_mean": 100, "output_tokens": 1000, "wall_seconds": 1000 / tps,
        "spec_totals": {"drafts": 10 if k else 0, "draft_tokens": 10 * k, "accepted": 10 if k else 0,
                        "per_pos": [5] * k}}))


class PolicyTests(unittest.TestCase):
    def test_oracle_beats_lookup_when_length_changes_best_k(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            # c=8: short prompts like K=5, long prompts like K=1; K=3 is the compromise.
            speeds = {"short": {0: 100, 1: 120, 3: 160, 5: 180}, "long": {0: 100, 1: 130, 3: 125, 5: 90}}
            for bucket, by_k in speeds.items():
                for k, tps in by_k.items():
                    cell(root, "none" if k == 0 else "eagle3", k, bucket, 8, tps)
            pol = aa.policies(aa.expand_k0(aa.load(root)))
            by = {p["bucket"]: p for p in pol}
            self.assertEqual(by["short"]["bs_lookup_k"], by["long"]["bs_lookup_k"])
            self.assertEqual(by["short"]["oracle_k"], 5)
            self.assertEqual(by["long"]["oracle_k"], 1)
            self.assertGreater(by["long"]["oracle_gain_over_bs_lookup_pct"], 0)
            self.assertIn("eagle3", aa.report(aa.load(root), pol))

    def test_buckets_and_request_counts(self):
        prompts = [{"prompt_id": str(i), "length": n, "source_record_id": str(i), "repo": "r", "prompt_token_ids": [1]}
                   for i, n in enumerate([100, 200, 1500, 3000, 5000, 600])]
        b = buckets(prompts)
        self.assertEqual({p["length"] for p in b["short"]}, {100, 200})
        self.assertEqual({p["length"] for p in b["long"]}, {1500, 3000})
        self.assertEqual(len(b["mixed"]), 4)
        self.assertEqual(len(requests_for(b["short"], 64)), 256)
        self.assertEqual(len(requests_for(b["short"], 1)), 16)
        self.assertEqual(len(list(engine_ids())), 13)


if __name__ == "__main__":
    unittest.main()
