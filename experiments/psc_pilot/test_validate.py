"""Guard against silently accepting missing timings or dropped pilot records."""

import json
from pathlib import Path
import tempfile
import unittest

from validate import validate_run


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


class ValidationTests(unittest.TestCase):
    def fixture(self, run, *, dropped=0, timing=True):
        (run / "raw").mkdir()
        (run / "manifest.json").write_text(json.dumps({"strategy": "target_only"}))
        maps = [{"type": "registered", "request_id": str(i), "internal_request_id": f"internal-{i}", "trial_id": "batch/target_only/0", "batch_plan_id": "batch", "prompt_id": f"prompt-{i}"} for i in range(4)]
        jsonl(run / "request_map.jsonl", maps)
        jsonl(run / "outputs.jsonl", [{"request_id": str(i), "token_ids": [7] * 64} for i in range(4)])
        rows = [{"type": "batch", "step": 1, "num_tokens": 4, "context_lengths_are_upper_bounds": False, "microbatched": False, "requests": [{"request_id": f"internal-{i}", "query_tokens": 1, "computed_tokens_cpu": 16, "prompt_tokens": 16} for i in range(4)]}, {"type": "engine_step", "step": 1}]
        rows += [{"type": "request"} for _ in range(4)]
        if timing:
            rows.append({"type": "timing", "step": 1, "phase": "target_forward", "gpu_timing_status": "complete", "gpu_elapsed_ms": 1.5})
        rows.append({"type": "summary", "dropped": dropped, "written": 1})
        jsonl(run / "raw/records.jsonl", rows)

    def test_complete_joined_capture_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            self.fixture(run)
            self.assertTrue(validate_run(run)[2]["passed"])

    def test_missing_phase_timing_fails_even_with_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            self.fixture(run, timing=False)
            self.assertFalse(validate_run(run)[2]["passed"])

    def test_any_dropped_record_marks_capture_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            self.fixture(run, dropped=1)
            self.assertFalse(validate_run(run)[2]["passed"])


if __name__ == "__main__":
    unittest.main()
