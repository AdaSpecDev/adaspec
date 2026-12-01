# Speculator sweep: Qwen3-8B on SWE-bench Verified

Benchmarks vLLM speculative-decoding methods on Qwen3-8B with SWE-bench Verified issue prompts (64 measured, 4 warmup, greedy, 512 max tokens). It runs at concurrency 1, 8 and 32 and writes CSVs plus a sanity-check report.

| Method | Drafter | k values |
|---|---|---|
| baseline | none | – |
| ngram | prompt lookup (1–3, 2–5) | 2, 4, 8 |
| suffix | suffix tree + cross-request cache | 4, 8, 16 (cap) |
| draft_model | Qwen/Qwen3-0.6B | 2, 3, 5 |
| eagle3 | RedHatAI/Qwen3-8B-speculator.eagle3 | 1, 2, 3, 5, 7 |
| eagle3 | AngelSlim/Qwen3-8B_eagle3 | 3, 5 |
| eagle3 + parallel_drafting (P-EAGLE) | RedHatAI/Qwen3-8B-speculator.peagle | 3, 5, 7 |
| dflash | RedHatAI/Qwen3-8B-speculator.dflash | 7, 15 |
| eagle (v1) | Tengyunw/qwen3_8b_eagle2_v0 (unofficial, best effort) | 3 |
| mtp | skipped: Qwen3-8B has no MTP head | – |

`grid.py` defines every config and pins each drafter's revision.

## Run (Bridges-2 login node, repo at `$ADASPEC_STORAGE/code/adaspec`)

```bash
bash experiments/spec_methods/submit.sh                    # prepare -> 27-task GPU array -> analyze
CONFIGS="0,13-17" SKIP_PREPARE=1 bash experiments/spec_methods/submit.sh   # subset (indices from grid.py --ids)
```

Without Slurm (one GPU box, e.g. RunPod), after `setup.sh` plus `uv pip install pyarrow==19.0.1 arctic-inference==0.1.1`:

```bash
export OMP_NUM_THREADS=4                         # containers often cap CPUs below nproc
export HF_HUB_ENABLE_HF_TRANSFER=0               # RunPod sets 1 without installing hf_transfer
export PATH="$ADASPEC_STORAGE/.venv/bin:$PATH"   # ninja, needed to JIT-build the ngram kernel
CAMPAIGN=pod-v1 CONFIGS="baseline eagle3_redhat_k3" bash experiments/spec_methods/run_local.sh   # resumable
```

The AdaSpec K-grid runs a fixed drafter at K = 0–7 across concurrency 1–64 and short/mixed/long prompt buckets. Run it with `adaspec_sweep.py` (one engine per drafter and K), then summarize with `adaspec_analyze.py`.

Results from the 2026-12-01 RunPod run are in [runpod-2026-12-01/RESULTS.md](runpod-2026-12-01/RESULTS.md).

Outputs go to `$ADASPEC_STORAGE/runs/<campaign>/`:

- `runs.csv` has one row per (config, concurrency) with these columns:
  - throughput, speedup vs baseline
  - latency p50/p90, TTFT, TPOT
  - acceptance length and rate
  - per-position acceptance rate
  - greedy output match vs baseline
- `requests.csv` has one row per request. At concurrency 1 it includes per-request acceptance, taken by diffing vLLM's spec-decode counters around each request. vLLM 0.22 has no `--per-request-spec-decode-metrics`.
- `sanity_report.md` has ranking tables and the best k per method. It also flags these problems:
  - failed runs
  - acceptance length outside [1, k+1]
  - speedup above the acceptance length
  - greedy outputs that diverge from baseline
  - per-request counters that don't add up to the run total
  - baseline throughput that doesn't rise with concurrency

## Attention backend: use FLASHINFER, not FLASH_ATTN

On 2026-12-01 we ran `vllm bench throughput` on an H100 with the pinned fork. The workload was Qwen3-8B, 32 concurrent requests, 1,500 input and 256 output tokens:

| `--attention-backend` | output tok/s |
|---|---|
| FLASH_ATTN (the auto-selected default; also hard-coded in `psc_pilot/collect.py`) | 175 |
| TRITON_ATTN | 1,999 |
| FLASHINFER | 2,262 |

Raw GPU bandwidth and FLOPS were normal (3.0 TB/s, 785 TFLOPS), so FLASH_ATTN in this build is about 12x too slow in batched decode. Both scripts here default to FLASHINFER. To override it, set `ATTN_BACKEND` or pass `--attention-backend`.

The midterm pilot's fit, T_verify ≈ 7.5 ms + 0.87 ms·B + 2.3 µs·ΣL, was measured with FLASH_ATTN. At 144 KB of KV per token, its 2.3 µs/token term implies about 60 GB/s of effective KV reads, which is about 50x below H100 bandwidth. Recheck those conclusions with FLASHINFER.

CPU-only tests: `python -m unittest test_spec_methods` (run from this folder).
