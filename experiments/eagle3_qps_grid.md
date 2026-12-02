# EAGLE-3 QPS sweep

| Setting | Value |
|---|---|
| Target | `Qwen/Qwen3-8B` |
| Drafter | `RedHatAI/Qwen3-8B-speculator.eagle3` |
| Runtime | One RunPod H100 80GB, patched vLLM 0.32.0, FP16, batch cap 100 |
| Prompts | Same 256 SWE-bench test issues per replay, 2,048 input tokens max, 64 output tokens |
| Steady traffic | 64–192 offered requests/sec in steps of 8 |
| Bursty traffic | Groups of 16 at 64, 128, and 192 offered requests/sec |
| Draft lengths | Fixed `K=1–10`. Three repeats for `K=1–3`, one for `K=4–10` |

Code · [QPS sweep](controller_qps_sweep.py) · [Serving harness](controller_serving.py) · [Model and dataset revisions](controller_pilot.py) · [RunPod launcher](runpod_controller_pilot.sh)

Git · The measured run used AdaSpec `cd44c8b` and vLLM fork `e7681b0fe5` plus local edits. The scheduler source for this reproduction is vLLM fork commit `906a52b52379868998a3b93eb278625c473d118e`.

Run from the parent of sibling `adaspec` and `vllm` checkouts, then paste into a RunPod shell.

```bash
bash adaspec/experiments/runpod_controller_pilot.sh --serving-qps-grid | pbcopy
```

See the [QPS sweep results](eagle3_qps_grid_results.md) for the measured throughput tables. Each run saves its summary to `results/eagle3-qps-grid/summary.json` under the printed pod directory.
