#!/usr/bin/env bash
# Run the complete paired A100 calibration and mixed-traffic comparison.
set -euo pipefail

cd -- "$(dirname -- "$0")"
export HF_HOME=/workspace/.cache/huggingface
export VLLM_LOGGING_LEVEL=ERROR
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_STANDALONE_COMPILE=0
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"

stage=calibration
on_exit() {
    status=$?
    if (( status == 0 )); then
        stage=complete
    fi
    printf '%s stage=%s exit=%s\n' "$(date -u +%FT%TZ)" "$stage" "$status" > suite-status.txt
}
trap on_exit EXIT
printf '%s stage=%s\n' "$(date -u +%FT%TZ)" "$stage" > suite-status.txt

if [[ ! -e results-a100-calibration/COMPLETE ]]; then
    resume=()
    [[ ! -s results-a100-calibration/runs.jsonl ]] || resume=(--resume)
    .venv/bin/python -u -X faulthandler validate_qps.py \
        --cases cases.json --output results-a100-calibration \
        --correctness-reference correctness.json --skip-correctness \
        --allow-output-differences --repeats 3 "${resume[@]}" \
        --scenarios steady64 steady128 steady192 bursty64 bursty128 bursty192 \
        --modes 1 2 3
fi
.venv/bin/python - <<'PY'
from pathlib import Path
path = Path("results-a100-calibration/COMPLETE")
path.write_text("complete\n")
PY
.venv/bin/python calibrate_a100.py results-a100-calibration
.venv/bin/python - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("results-a100-calibration/calibration_summary.json").read_text())
for row in rows:
    medians = row["medians"]
    print(row["scenario"], "winner", row["best_k"],
          "throughput", {k: round(v, 2) for k, v in medians.items()}, flush=True)
if len({row["best_k"] for row in rows}) < 2:
    raise SystemExit(
        "CALIBRATION_HAS_NO_DISTINCT_WINNERS: dynamic is not expected to beat "
        "the best fixed K on these measured regimes; mixed suite not started"
    )
PY

stage=mixed_comparison
printf '%s stage=%s\n' "$(date -u +%FT%TZ)" "$stage" > suite-status.txt
if [[ ! -e results-a100-mixed/COMPLETE ]]; then
    resume=()
    [[ ! -s results-a100-mixed/runs.jsonl ]] || resume=(--resume)
    .venv/bin/python -u -X faulthandler validate_qps.py \
        --cases cases.json --output results-a100-mixed \
        --correctness-reference correctness.json --skip-correctness \
        --allow-output-differences --repeats 3 --offered-signals "${resume[@]}" \
        --calibration-table results-a100-calibration/a100_qps_grid_results.md \
        --scenarios rate_change traffic_change \
        --modes 1 2 3 dynamic oracle
fi
.venv/bin/python - <<'PY'
from pathlib import Path
path = Path("results-a100-mixed/COMPLETE")
path.write_text("complete\n")
PY
.venv/bin/python summarize_validation.py results-a100-mixed
tar -czf a100-results.tar.gz \
    results-a100-calibration/a100_qps_grid_results.md \
    results-a100-calibration/calibration_summary.json \
    results-a100-calibration/metadata.json \
    results-a100-calibration/runs.jsonl \
    results-a100-mixed/summary.json \
    results-a100-mixed/metadata.json \
    results-a100-mixed/runs.jsonl \
    suite.log suite-status.txt
