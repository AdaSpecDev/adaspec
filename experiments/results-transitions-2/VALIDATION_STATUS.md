# QPS controller A100 diagnostic — incomplete

RunPod pod `7uqs531kdce9bv` (A100 80GB) was stopped and verified in state
`EXITED` / `stopped` after two warmup crashes. Do not present this directory as
a completed validation or as evidence of a dynamic-controller improvement.

## Saved measurements

These are one repeat of synchronized-wave traffic on A100. They are not
comparable with the published H100 throughput table.

| Scenario | K=1 tok/s | K=2 tok/s | K=3 tok/s | Dynamic tok/s |
|---|---:|---:|---:|---:|
| steady/bursty change at 192 QPS | 1284.90 | 1276.05 | 1243.64 | 1272.48 |
| steady 64/128/64 QPS | not obtained | not obtained | not obtained | 1299.77 |

The rate-change dynamic run transitioned `1 -> 3 -> 1`, but K=3 persisted into
the next phase while the trailing-one-second QPS window drained. The phase-tagged
sets were `{1}`, `{1, 3}`, `{1, 3}`. The traffic-change dynamic row transitioned
`1 -> 2`; its scheduler-side arrival CV classified nearly all traffic as bursty,
so it did not demonstrate the intended initial steady K=3 choice.

The traffic-change dynamic row predates phase tagging in the harness. Keep its
original JSON unchanged; no output or transition field has been backfilled.

## Correctness limitations

Batch-1 outputs matched for target-only, fixed K=1/2/3, and the K-cycle smoke
check. At batch 4, request 3 diverged after 50 identical tokens for every
speculative mode, including the K-cycle. This is not full output equivalence.

## Harness failures

The three missing fixed-K rate-change runs never started. Warmup first crashed
with exit 139 in `gpu_input_batch.py:update_req_spec_token_ids`, writing past
the token buffer at maximum prompt/output length. Increasing target and draft
`max_model_len` from 2133 to 2137 was insufficient; the second run crashed in
`renderers/base.py:validate_token_ids`. The complete remote logs remain in
`/workspace/adaspec-validation/resume-rate-change.log` and
`resume-rate-change-fixed.log` on the stopped pod.

Before spending more GPU time, reproduce warmup with a short prompt suite and
diagnose the speculative-token/context-boundary handling. Do not mix new runs
using a different context setting with the existing timing rows.

The saved dynamic measurements are useful implementation diagnostics only: they
show state changes and expose traffic-classification/boundary behavior. They do
not validate H100 thresholds, establish a speedup, or establish correctness.
