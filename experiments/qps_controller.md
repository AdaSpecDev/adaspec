# Experimental QPS state machine

`qps_controller.QPSController` uses the medians in
`eagle3_qps_grid_results.md` (commit `9652f52`). It is opt-in and specific to
Qwen3-8B + EAGLE-3 on H100, with the sweep's workload and runtime assumptions.
No dynamic-controller throughput improvement has been measured yet.

## Selection and transition rules

- States: K=1, 2, 3. Start in K=1; the sweep did not measure K=0.
- Use the nearest measured QPS row, breaking distance ties toward lower QPS.
  Do not extrapolate beyond 64–192 QPS; hold the current state there.
- Choose the largest measured median throughput in that row. Switch only if
  it exceeds the current state's measured throughput by more than 0.5%.
- Require 32 verified drafted-token observations, three consecutive matching
  decisions, and one second in the current state. Otherwise hold.
- Interarrival coefficient of variation (CV) selects the traffic table:
  enter bursty at CV >= 1.5, return to steady at CV <= 0.75, retain the previous
  classification between these bounds. Unknown CV holds the current K.

The steady table uses QPS steps of 8: nearest-row boundaries are 68, 76, ...,
188. Bursty measurements exist only at 64, 128, 192, so their inferred boundaries
are 96 and 160. These nearest-neighbor boundaries are provisional interpolation,
not measured transition points. The CV bounds, gain margin, and stability
parameters are engineering choices, not fitted experimental findings.

Expected choices from startup: steady 64 -> K=1, steady 128 -> K=3;
bursty 64 -> K=2, bursty 128 -> K=3, bursty 192 -> K=2.
At steady 144, K=2 and K=3 are near tied; retain K=3 if already there.

Acceptance is currently a sample-availability gate, not a calibrated acceptance
threshold. Published results contain no acceptance-conditioned performance data.
The pooled rate also changes with K; acceptance-dependent edges need separate
measurements. The three-repeat medians and inconsistent paired wins do not
provide statistical confidence for every table entry.

## Integration

`qps_controller.py` contains the policy and scheduler entry point.
`qps_calibration.py` reads the published throughput tables or a calibration
table supplied to the controller.

Requires the local sibling vLLM scheduler changes that provide `ControllerSignals`
with `arrival_cv`. The repository's pinned older vLLM revision does not supply
these signals. From an environment using that modified vLLM checkout, place
`adaspec/experiments` on PYTHONPATH and pass `scheduler_cls=make_scheduler()` from
`qps_controller` when constructing the engine. Configure method `eagle3`,
`num_speculative_tokens=3`, and data_parallel_size=1. Other methods are rejected.
The existing fixed-K sweep and historical batch-feature experiments are not
converted to this controller by this change.

Arrival CV uses scheduler admission timestamps. Validate it against offered
arrival traces: admission delays can make steady offered traffic appear bursty.
Use matching graph coverage for K=1,2,3 when measuring controller performance.

## CPU checks

Run with the project's virtual-environment Python:

```bash
.venv/bin/python -m unittest discover -s experiments -p test_qps_controller.py -v
```

GPU output equivalence, end-to-end serving replay, and dynamic-versus-static
throughput/latency evaluation are still required before deployment.
