# Speculative decoding sweep: Qwen3-8B on SWE-bench Verified (RunPod H100, 2026-12-01)

This sweep had two parts:

1. **Method comparison.** Which vLLM speculative-decoding methods speed up Qwen3-8B on SWE-bench Verified prompts, and at what load?
2. **AdaSpec K-grid.** With the drafter fixed, does the best draft length K depend on context length as well as batch size? This is the gap a context-aware controller could exploit over vLLM's batch-size lookup (`num_speculative_tokens_per_batch_size`).

The method comparison is complete except for the draft-model run, which is invalid. The K-grid is **partial**: the RunPod pod stopped mid-run. Only the EAGLE-3 drafter (K = 0–3) finished. The Qwen3-0.6B draft-model engines all failed at startup ([Known issues](#known-issues)).

## Key findings

1. **Speedup falls with load for every method.** EAGLE-3 is the only method that still breaks even at 32 concurrent requests:
   - **EAGLE-3:** 1.38x at concurrency 1 and 1.22x at 8 (best K=1); 1.02x at 32 (best K=3).
   - **ngram and suffix:** they help only at concurrency 1 (1.08x and 1.16x) and are 22–23% slower than no speculation at concurrency 32.
2. **DFlash (k=15) is fastest at concurrency 1 (1.61x) but collapses under load (0.56x at 32).** It proposes 15 tokens per step and only about 1.3 are accepted.
3. **Small K wins under load.**
   - EAGLE-3 acceptance falls steeply with position: 0.62, 0.39, 0.21, 0.11, 0.06 for positions 1–5.
   - So K=5 is never best, and K=1 is best or within 2% of best for concurrency up to 32.
4. **AdaSpec signal (partial, EAGLE-3 only): the best K depends on context length at the same batch size.**
   - With long prompts (mean 1,956 tokens), K=3 beats K=1 at concurrency 8, 16 and 32, by 3.1%, 4.3% and 7.0%.
   - With short prompts (mean 171 tokens), K=1 is best everywhere.
   - The batch-size-only lookup must pick one K per concurrency, so it loses up to 7.0% (mean 0.7%) against a per-(concurrency, length) oracle.
   - Acceptance length is the same across length buckets (1.65–1.66 at K=1), so the difference comes from **step cost**, not acceptance. With long contexts, the extra verified tokens add little to an attention pass that already reads a large KV cache.
5. **Infrastructure finding that affects earlier team results.** In the pinned vLLM fork (0.22, commit `0b3ba88`), the `FLASH_ATTN` backend runs batched decode about **12x slower** than `FLASHINFER`.
   - The PSC midterm pilot forced `FLASH_ATTN` for the target and, through auto-selection, for the drafter.
   - Its conclusions about step-time scaling and drafter cost should be rechecked ([Infrastructure findings](#infrastructure-findings)).

## Setup

| | |
|---|---|
| GPU | 1× NVIDIA H100 80GB HBM3 (RunPod; container capped at about 24 CPUs) |
| vLLM | team fork `AdaSpecDev/vllm` @ `0b3ba88f`, installed by `setup.sh` (reports `0.1.dev16958+g0b3ba88f1`); torch 2.11.0+cu129 |
| Attention backend | `FLASHINFER` for target and drafters (DFlash drafter: auto, which resolves to `FLASH_ATTN`) |
| Target | `Qwen/Qwen3-8B` @ `b968826d`, bf16 |
| Drafters | `Qwen/Qwen3-0.6B` @ `c1899de2`; `RedHatAI/Qwen3-8B-speculator.eagle3` @ `08610ffa`; `RedHatAI/Qwen3-8B-speculator.peagle` @ `9cb73539`; `RedHatAI/Qwen3-8B-speculator.dflash` @ `1a11b170` |
| Prompts | SWE-bench Verified issue text, Qwen3 chat template, thinking disabled; built by `experiments/psc_pilot/prepare.py` |
| Sampling | greedy (temperature 0), `max_tokens=512`, EOS not ignored (all requests reached 512 tokens), seed 42 |
| Engine | CUDA graphs on, prefix caching off, `gpu_memory_utilization=0.85`, `max_num_seqs` = concurrency (method comparison) or 64 (K-grid) |

Exact engine arguments and speculative configs for every run are in `provenance.json`.

**Load model.** Load is closed-loop: exactly *c* requests are in flight, and a new one is added whenever one finishes. Each measurement follows a warmup on held-out prompts.

- **Method comparison:** 64 measured requests per (config, concurrency), with a fresh engine process for each. Suffix decoding's cross-request cache never sees outputs from another concurrency level.
- **K-grid:** one engine per (drafter, K). Each (bucket, concurrency) cell runs max(16, 4c) requests, cycling through the bucket's prompts.

**Prompt buckets (K-grid).** The thresholds are the same as in `experiments/swebench_sweep/prepare_sweep.py`:

| bucket | prompts | mean prompt tokens |
|---|---|---|
| short | ≤256 tokens | 171 |
| long | 1,024–4,096 tokens | 1,956 |
| mixed | alternating short and long | 932 |

**Metrics.**

| metric | definition |
|---|---|
| output tok/s | generated tokens ÷ wall time of the measured window |
| speedup | output tok/s ÷ baseline (K=0) output tok/s at the same concurrency, and bucket for the K-grid |
| TPOT | (latency − TTFT) ÷ (output tokens − 1), averaged over requests |
| acceptance length | 1 + accepted draft tokens ÷ verification steps. Tokens emitted per step, including the bonus token. Range 1 to K+1. |
| draft acceptance rate | accepted ÷ proposed draft tokens |
| per-position acceptance | fraction of steps in which draft position *i* was accepted |

Acceptance counters come from vLLM's Prometheus spec-decode counters (`llm.get_metrics()`). At concurrency 1 they are diffed around each request, which gives exact **per-request** acceptance in `method_comparison/requests.csv`. This build has no `--per-request-spec-decode-metrics`.

## 1. Method comparison

The configs in this comparison:

| config | method | drafter | settings |
|---|---|---|---|
| baseline | none | – | – |
| `ngram_k4_n1-3` | n-gram prompt lookup | – | K=4, lookup window 1–3 |
| `suffix_k8` | suffix decoding | – | K≤8 (arctic-inference 0.1.1) |
| `draft0.6b_k3` | draft model | Qwen3-0.6B | K=3 |
| `eagle3_redhat_k{1,3,5}` | EAGLE-3 | RedHat EAGLE-3 head (trained for K=3) | K=1, 3, 5 |
| `peagle_redhat_k7` | P-EAGLE (EAGLE-3 with `parallel_drafting`) | RedHat P-EAGLE head | K=7 |
| `dflash_redhat_k15` | DFlash | RedHat DFlash head | K=15 |
| MTP | not run | – | Qwen3-8B has no MTP head |

### Concurrency 1

| config | K | output tok/s | speedup | TPOT ms | TTFT p50 ms | latency p50 s | accept. length | draft accept. rate |
|---|---|---|---|---|---|---|---|---|
| dflash_redhat_k15 | 15 | 227 | 1.61x | 4.3 | 40 | 2.30 | 2.34 | 0.09 |
| eagle3_redhat_k1 | 1 | 195 | 1.38x | 5.0 | 33 | 2.60 | 1.64 | 0.64 |
| eagle3_redhat_k3 | 3 | 191 | 1.36x | 5.1 | 41 | 2.66 | 2.22 | 0.41 |
| eagle3_redhat_k5 | 5 | 167 | 1.19x | 5.9 | 46 | 3.06 | 2.37 | 0.27 |
| suffix_k8 | 8 | 164 | 1.16x | 6.0 | 27 | 3.13 | 1.55 | 0.27 |
| ngram_k4_n1-3 | 4 | 153 | 1.08x | 6.5 | 26 | 3.40 | 1.54 | 0.14 |
| baseline | 0 | 141 | 1.00x | 7.0 | 29 | 3.61 | - | - |
| peagle_redhat_k7 (suspect) | 7 | 132 | 0.93x | 7.5 | 39 | 3.85 | 1.27 | 0.04 |
| draft0.6b_k3 (invalid) | 3 | 82 | 0.58x | 12.1 | 52 | 6.35 | 2.63 | 0.54 |

### Concurrency 8

| config | K | output tok/s | speedup | TPOT ms | TTFT p50 ms | latency p50 s | accept. length | draft accept. rate |
|---|---|---|---|---|---|---|---|---|
| eagle3_redhat_k1 | 1 | 1282 | 1.22x | 6.1 | 44 | 3.17 | 1.64 | 0.64 |
| eagle3_redhat_k3 | 3 | 1243 | 1.19x | 6.1 | 52 | 3.18 | 2.22 | 0.41 |
| dflash_redhat_k15 | 15 | 1176 | 1.12x | 6.4 | 55 | 3.36 | 2.32 | 0.09 |
| eagle3_redhat_k5 | 5 | 1093 | 1.04x | 6.9 | 60 | 3.58 | 2.36 | 0.27 |
| baseline | 0 | 1049 | 1.00x | 7.4 | 112 | 3.91 | - | - |
| suffix_k8 | 8 | 1023 | 0.97x | 7.5 | 36 | 3.91 | 1.54 | 0.27 |
| ngram_k4_n1-3 | 4 | 940 | 0.90x | 8.1 | 35 | 4.21 | 1.55 | 0.14 |
| peagle_redhat_k7 (suspect) | 7 | 862 | 0.82x | 9.1 | 53 | 4.68 | 1.27 | 0.04 |
| draft0.6b_k3 (invalid) | 3 | 301 | 0.29x | 25.9 | 158 | 13.17 | 2.61 | 0.54 |

### Concurrency 32

| config | K | output tok/s | speedup | TPOT ms | TTFT p50 ms | latency p50 s | accept. length | draft accept. rate |
|---|---|---|---|---|---|---|---|---|
| eagle3_redhat_k3 | 3 | 3395 | 1.02x | 8.4 | 399 | 4.49 | 2.21 | 0.40 |
| eagle3_redhat_k1 | 1 | 3383 | 1.01x | 8.7 | 370 | 4.66 | 1.64 | 0.64 |
| baseline | 0 | 3340 | 1.00x | 8.8 | 390 | 5.02 | - | - |
| eagle3_redhat_k5 | 5 | 3023 | 0.91x | 9.2 | 382 | 4.87 | 2.37 | 0.27 |
| suffix_k8 | 8 | 2596 | 0.78x | 10.9 | 86 | 5.86 | 1.55 | 0.27 |
| ngram_k4_n1-3 | 4 | 2567 | 0.77x | 11.3 | 88 | 6.01 | 1.53 | 0.13 |
| peagle_redhat_k7 (suspect) | 7 | 1991 | 0.60x | 14.7 | 464 | 7.80 | 1.27 | 0.04 |
| dflash_redhat_k15 | 15 | 1860 | 0.56x | 14.8 | 415 | 7.89 | 2.31 | 0.09 |
| draft0.6b_k3 (invalid) | 3 | 350 | 0.10x | 86.7 | 809 | 45.52 | 2.62 | 0.54 |

### Per-position acceptance (concurrency 1)

| config | pos 1 | pos 2 | pos 3 | pos 4 | pos 5 | pos 6 | pos 7 |
|---|---|---|---|---|---|---|---|
| dflash_redhat_k15 | 0.57 | 0.30 | 0.17 | 0.10 | 0.06 | 0.04 | 0.03 |
| eagle3_redhat_k1 | 0.64 | - | - | - | - | - | - |
| eagle3_redhat_k3 | 0.62 | 0.39 | 0.21 | - | - | - | - |
| eagle3_redhat_k5 | 0.61 | 0.38 | 0.20 | 0.11 | 0.06 | - | - |
| suffix_k8 | 0.33 | 0.12 | 0.05 | 0.02 | 0.01 | 0.01 | 0.01 |
| ngram_k4_n1-3 | 0.25 | 0.14 | 0.09 | 0.07 | - | - | - |
| peagle_redhat_k7 | 0.26 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| draft0.6b_k3 | 0.71 | 0.52 | 0.40 | - | - | - | - |

The Qwen3-0.6B draft model has the highest acceptance of any method (0.71, 0.52, 0.40). Its throughput is invalid only because of the attention-backend bug below, so a correct rerun should be competitive at low concurrency.

### Reading the method comparison

- **Load sensitivity tracks wasted verification work.** DFlash, P-EAGLE, ngram and suffix propose many tokens that get rejected (4–27% draft acceptance). At concurrency 1 the target pass is memory-bound, so the extra verified tokens are nearly free. At concurrency 32 they compete for compute, and those methods drop to 0.56–0.78x.
- **K=1 versus K=3 for EAGLE-3.** K=1 wins at low concurrency because a second draft position is accepted only 39% of the time. K=3 edges ahead at concurrency 32 (1.02x versus 1.01x), which is within noise.
- **suffix and ngram have the lowest TTFT** at every concurrency level, because they have no drafter to prefill. Model-based drafters must also prefill the prompt in the drafter.

## 2. AdaSpec K-grid (partial: EAGLE-3 drafter)

The EAGLE-3 drafter is fixed. Completed engines:
- K=0: 21 of 21 cells
- K=1: 21 of 21
- K=2: 21 of 21
- K=3: 15 of 21 (mixed bucket only at concurrency 1)

K=4, 5 and 7 were not reached, and the Qwen3-0.6B engines failed.

### Speedup over K=0 by bucket and concurrency

**Bold** is the best K in that cell. K=0 rows give absolute tok/s.

| bucket | K | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 | c=64 |
|---|---|---|---|---|---|---|---|---|
| short | 0 (tok/s) | 142 | 282 | 557 | 1089 | 2076 | 3911 | 6812 |
| short | 1 | **1.45x** | **1.44x** | **1.40x** | **1.33x** | **1.24x** | **1.12x** | 0.97x |
| short | 2 | 1.39x | 1.38x | 1.36x | 1.30x | 1.21x | 1.07x | 0.95x |
| short | 3 | 1.44x | 1.41x | 1.36x | 1.25x | 1.21x | 1.09x | 0.93x |
| mixed | 0 (tok/s) | 144 | 284 | 548 | 1019 | 1851 | 3054 | 4569 |
| mixed | 1 | **1.38x** | **1.32x** | **1.31x** | **1.17x** | **1.11x** | 1.00x | 0.85x |
| mixed | 2 | 1.32x | 1.27x | 1.24x | 1.16x | 1.10x | 1.00x | 0.88x |
| mixed | 3 | 1.35x | - | - | - | - | - | - |
| long | 0 (tok/s) | 139 | 269 | 509 | 939 | 1605 | 2524 | 3453 |
| long | 1 | 1.31x | 1.29x | **1.28x** | 1.16x | 1.07x | 0.94x | 0.77x |
| long | 2 | 1.30x | 1.29x | 1.26x | 1.18x | 1.06x | 0.98x | 0.81x |
| long | 3 | **1.32x** | **1.30x** | 1.26x | **1.20x** | **1.12x** | **1.00x** | 0.83x |

Speculation stops paying off at concurrency 64 in every bucket, so K=0 is best there. That cutoff arrives earlier for long prompts: speculation is already slower at concurrency 32 with K=1 (0.94x).

### Acceptance length does not depend on context length

| bucket | mean prompt tokens | K=1 | K=2 | K=3 |
|---|---|---|---|---|
| short | 171 | 1.65 | 2.03 | 2.24 |
| mixed | 932 | 1.66 | 2.04 | 2.27 |
| long | 1956 | 1.66 | 2.04 | 2.26 |

Context length changes the best K only through step cost, not through acceptance.

### Batch-size lookup versus context-aware oracle

- **Batch-size lookup:** for each concurrency, the single K with the best geometric-mean speedup across the three buckets. This is the tuned version of vLLM's `num_speculative_tokens_per_batch_size`.
- **Oracle:** the best K for each (concurrency, bucket) cell.

| c | bucket | lookup K | lookup speedup | oracle K | oracle speedup | oracle gain |
|---|---|---|---|---|---|---|
| 1 | long | 1 | 1.31x | 3 | 1.32x | 0.3% |
| 2 | long | 1 | 1.29x | 3 | 1.30x | 0.5% |
| 8 | long | 1 | 1.16x | 3 | 1.20x | 3.1% |
| 16 | long | 1 | 1.07x | 3 | 1.12x | 4.3% |
| 32 | long | 1 | 0.94x | 3 | 1.00x | 7.0% |
| 32 | mixed | 1 | 1.00x | 0 | 1.00x | 0.2% |
| all other 15 cells | | | | same K | | 0.0% |

The oracle disagrees with the lookup in 6 of 21 cells. The gain is 0.7% on average and 7.0% at most. All of the meaningful gain is in the **long** bucket at concurrency ≥ 8.

**What this means for AdaSpec.**

- **Direction.** Context length matters, but in the opposite direction from the midterm hypothesis. Long-context batches want a *larger* K, not a smaller one.
- **Why that's plausible.** When a step is dominated by reading a large KV cache, verifying extra query tokens is relatively cheap. The 7% figure is also a lower bound on the gap, because K=4–7 and the mixed-bucket K=3 cells are missing.
- **Before relying on it,** the effect needs:
  - repeats, to measure noise; each cell here was run once
  - the full K range
  - the Qwen3-0.6B drafter, whose per-step cost grows with its own KV cache, so its long-context behavior may differ

## Infrastructure findings

1. **`FLASH_ATTN` is about 12x slower in batched decode in this fork build.**
   - `vllm bench throughput` with Qwen3-8B, 32 concurrent requests, 1,500 input and 256 output tokens, H100:
     - `FLASH_ATTN` (FA3): 175 tok/s
     - `TRITON_ATTN`: 1,999 tok/s
     - `FLASHINFER`: 2,262 tok/s
   - The raw GPU was normal: 785 bf16 TFLOPS and 3.0 TB/s copy.
   - The PSC midterm fit, T_verify ≈ 7.5 ms + 0.87 ms·B + 2.3 µs per KV token, implies about 60 GB/s of effective KV reads. That's roughly 50x below H100 bandwidth and matches this slow path.
   - The pilot's conclusion that drafter cost dominates and grows with KV state was measured with the drafter on the same backend. It should be re-measured on `FLASHINFER`.
2. **The drafter's attention backend is chosen separately from the target's.**
   - `--attention-backend` (`attention_backend=`) does not reach the drafter. With `speculative_config.attention_backend` unset, the drafter auto-selects `FLASH_ATTN`.
   - The scripts now set it explicitly for model-based drafters, except DFlash, which needs non-causal attention.
3. **Running these scripts outside Slurm** (on RunPod in this sweep) needs three settings: `ninja` on `PATH` (the ngram GPU kernel is JIT-built), `HF_HUB_ENABLE_HF_TRANSFER=0`, and `OMP_NUM_THREADS=4`. All three are in `run_local.sh` usage notes in `README.md`.

## Known issues

| issue | effect | status |
|---|---|---|
| `draft0.6b_k3` drafter ran on `FLASH_ATTN` | method comparison throughput for the draft model is invalid (0.58x, 0.29x and 0.10x); its acceptance numbers are valid | fixed in code; the rerun was lost when the pod stopped |
| All Qwen3-0.6B K-grid engines failed at startup | no draft-model data in the K-grid | not diagnosed; the logs were lost with the pod. Likely cause: the `draft_model` drafter does not support `FLASHINFER` in this build. Next step: a 3-minute backend check (`FLASHINFER`, `TRITON_ATTN`) before rerunning |
| P-EAGLE acceptance 0.26 at position 1, ≤0.01 after | the P-EAGLE result is not meaningful | likely the parallel-drafting setup (`mask_token_id` or checkpoint compatibility) in this fork; not investigated |
| Greedy outputs match the baseline exactly for only 2–5% of requests; the average matching prefix is 22–28% of tokens | does not affect speed or acceptance numbers | this happens for ngram too, which cannot change outputs in exact arithmetic, so it points to bf16 numerical divergence between the baseline decode path and the multi-token verify path (FULL versus PIECEWISE CUDA graphs) rather than a correctness bug. Not confirmed: per-token outputs were not preserved |
| One run per cell | no noise estimate; differences under about 3% (e.g. EAGLE-3 K=1 vs K=3 at concurrency 32) are not significant | add repeats in the next run |
| EAGLE-1 (`Tengyunw/qwen3_8b_eagle2_v0`), AngelSlim EAGLE-3 and the other K values in `grid.py` | not run | removed for disk space (50 GB pod) and time |
| MTP | not applicable | Qwen3-8B has no MTP head |
| ngram proposes slightly fewer than steps × K tokens (62,753 vs 62,784 at concurrency 1) | none | ngram drafts are variable-length when no match is found |

## Files

| file | contents |
|---|---|
| `method_comparison/runs.csv` | One row per (config, concurrency): throughput, latency, TTFT, TPOT, acceptance counts and rates, per-position acceptance (`accept_rate_pos0`–`14`), speedup vs baseline, greedy match. The `notes` column marks invalid, suspect and skipped rows. |
| `method_comparison/requests.csv` | One row per request (1,728 rows): prompt and output length, latency, TTFT, TPOT. At concurrency 1 it also has per-request drafts, accepted tokens and acceptance length. |
| `adaspec_kgrid/cells.csv` | One row per (drafter, K, bucket, concurrency): throughput, TPOT, acceptance length and rate, per-position acceptance. TPOT is blank for the 15 K=3 cells, which were recovered from summary-only backups. |
| `adaspec_kgrid/policies.csv` | Per (concurrency, bucket): K=0 throughput, batch-size-lookup K and speedup, oracle K and speedup, oracle gain. |
| `provenance.json` | GPU, vLLM commit, torch, pinned model revisions, sampling settings, and the exact speculative config and engine arguments for every run and K-grid engine. |

## Reproduce

Code is in `experiments/spec_methods/`; see its `README.md`. On a single-GPU machine after `setup.sh`:

```bash
uv pip install pyarrow==19.0.1 arctic-inference==0.1.1
export OMP_NUM_THREADS=4 HF_HUB_ENABLE_HF_TRANSFER=0 PATH="$ADASPEC_STORAGE/.venv/bin:$PATH"
cd experiments/spec_methods && python prepare.py
CAMPAIGN=method-comparison bash run_local.sh                       # method comparison
python adaspec_sweep.py --campaign adaspec-kgrid --engine none_k0   # repeat for each id in adaspec_sweep.engine_ids()
python adaspec_analyze.py $ADASPEC_STORAGE/runs/adaspec-kgrid
```

On PSC: `bash experiments/spec_methods/submit.sh`.

## Next steps

1. Find a working attention backend for the Qwen3-0.6B drafter, then run its K-grid (K = 0–7). This is the primary AdaSpec configuration.
2. Finish the EAGLE-3 K-grid: K=3 for the mixed bucket, and K = 4, 5, 7. Add 2–3 repeats per cell for error bars.
3. Re-measure the midterm step-time model on `FLASHINFER`.
4. Investigate P-EAGLE.
5. Keep per-token outputs so greedy divergence can be traced to its first differing token.
