# QPS draft-length controller: A100 handover

Updated: 2026-12-03. Start with `bash experiments/qps_handover.sh status`.

## Current state

| Item | State | What it means |
|---|---|---|
| RunPod A100 | **Running updated experiments** | Pod `nnkh664kmav1gy`, A100 80GB PCIe, $2.09/hour |
| Latest published sweep | Varun commit `9652f52` | H100 Qwen3-8B/EAGLE-3 medians; **not A100 thresholds** |
| Local integration commit | `d060770` | Adds QPS dynamic state transitions |
| Controller unit tests | 12 tests plus 5 subtests passed | Includes offered signals and oracle tests |
| Dynamic speedup | **Not established** | Existing one-repeat diagnostic lost 0.97% to best fixed K |
| Output correctness | **Not established** | Batch-4 request 3 differed after 50 common tokens in all speculative modes |
| Validation harness | **Implemented; GPU validation in progress** | Offered signals, oracle, calibration table, and resumable runs added |

Do not start another pod while the current suite runs. A stopped pod must show
`desiredStatus=EXITED` and `runtimeStatus=stopped`.

## Commands

Run from the `adaspec` checkout. The script defaults to the existing pod,
SSH key, sibling vLLM checkout, and `/workspace/adaspec-validation`.

```bash
bash experiments/qps_handover.sh status
bash experiments/qps_handover.sh check
bash experiments/qps_handover.sh ssh
bash experiments/qps_handover.sh stop
```

`smoke` starts the pod, uploads files,
and runs only a short smoke. `resume DIR` resumes a suite. Both commands can
incur GPU charges. Always run `stop` afterward and confirm its output.

If a different machine is used, set `RUNPODCTL`, `ADASPEC_SSH_KEY`,
`ADASPEC_VLLM`, and `ADASPEC_POD_ID`. The RunPod account credentials are
already configured locally through `runpodctl`; do not copy credentials into
the handover or commit them.

## Architecture and thresholds

One-second request arrivals supply QPS and interarrival CV. Recent verification
supplies drafted/accepted counts. The controller chooses one K for every batch.
States are K=1, K=2, K=3; it starts at K=1.

Current provisional rules (H100 calibration, not valid A100 conclusions):

| Rule | Current value |
|---|---|
| QPS selection | Nearest measured row; no extrapolation outside 64–192 QPS |
| Traffic classification | Enter bursty at CV >= 1.5; return steady at CV <= 0.75 |
| Candidate | Highest measured throughput for that traffic/QPS row |
| Switch margin | Candidate must beat current K by >0.5% |
| Evidence gate | >=32 recent verified draft tokens; acceptance must exist |
| Stability | Three consecutive matching decisions and >=1 second state dwell |

Acceptance is only an evidence gate. No acceptance cutoff has been calibrated.
Scheduler admission CV previously made steady offered traffic look bursty, so
the unfinished offered-signal path must use scheduled arrival timestamps.

## Existing diagnostic results

One A100 repeat, synchronized-wave traffic. These rows are incomplete and not
comparable to the H100 table. Preserve `results-transitions-2/` unchanged.

| Scenario | K=1 tok/s | K=2 tok/s | K=3 tok/s | Dynamic tok/s |
|---|---:|---:|---:|---:|
| Steady/bursty at 192 QPS | 1284.90 | 1276.05 | 1243.64 | 1272.48 |
| Steady 64/128/64 QPS | Missing | Missing | Missing | 1299.77 |

Rate-change dynamic selected `1 -> 3 -> 1`, but K=3 persisted while trailing
QPS drained. Traffic-change selected `1 -> 2` because admission CV classified
traffic as bursty. These are diagnostics, not a dynamic-controller win.

## Next work, in order

1. Finish `validate_qps.py`: define `OfferedSignals` and `OracleController`,
   update offered signals before each engine step, preserve scheduler and
   offered QPS separately in logs, set phase before transitions, and store
   transition validation without hiding failures. Add focused CPU tests.
2. Re-run local controller tests and smoke warmup. Context sizing is
   `2048 + 64 + 2*3 + 1 = 2119`; `require_draft_headroom()` is required.
   Warmup uses four prompts per fixed K, not the entire 100-prompt suite.
3. Calibrate fixed K=1/2/3 on A100 for steady and bursty 64/128/192 QPS,
   same prompts/traces, at least three repeats. Write a new table with GPU,
   model/draft revisions, workload, and repeat count. Pass it using
   `--calibration-table`; do not overwrite Varun's H100 evidence.
4. Only if measured phases have distinct fixed-K winners, construct a mixed
   trace with long phases. Compare dynamic against **every** fixed K and an
   oracle on identical traces. Report medians, paired gains, transitions,
   latency, output differences, and raw rows. A predetermined win is not a
   valid experiment; report the result even if dynamic loses.
5. Download results, retain logs, and stop/verify the pod.

## Important paths

| Location | Purpose |
|---|---|
| `adaspec/experiments/qps_controller.py` | State machine and calibration-table loader |
| `adaspec/experiments/validate_qps.py` | Incomplete serving/oracle validation harness |
| `adaspec/experiments/results-transitions-2/` | Existing incomplete A100 diagnostics |
| `vllm/v1/core/sched/scheduler.py` | ControllerSignals scheduler hook |
| `vllm/v1/spec_decode/dynamic/` | Dynamic controller integration |
| Remote `/workspace/adaspec-validation` | Environment, cases, runs, and crash logs |

The previous warmup crashes are recorded in `VALIDATION_STATUS.md`. Do not mix
new timings with old rows after changing context or harness behavior.
