#!/usr/bin/env bash
# Run the sweep on a single GPU without Slurm (e.g. a RunPod pod).
# Usage: CAMPAIGN=name CONFIGS="baseline eagle3_redhat_k3 ..." bash run_local.sh
#   CONFIGS defaults to every id in grid.py; CONCURRENCY defaults to "1 8 32".
# Runs are resumable: a (config, concurrency) whose status.json says complete
# or skipped is not rerun. Analysis is refreshed after every config.
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ADASPEC_STORAGE="${ADASPEC_STORAGE:?set ADASPEC_STORAGE}"
python_bin="$ADASPEC_STORAGE/.venv/bin/python"
campaign="${CAMPAIGN:?set CAMPAIGN}"
out="$ADASPEC_STORAGE/runs/$campaign"
mkdir -p "$out"
cd "$here"
[[ -f "$ADASPEC_STORAGE/data/spec-methods-v1/prompts.jsonl" ]] || "$python_bin" prepare.py || exit 1
configs="${CONFIGS:-$("$python_bin" grid.py --ids)}"
for config in $configs; do
  for c in ${CONCURRENCY:-1 8 32}; do
    status="$out/$config/c$c/status.json"
    if [[ -f "$status" ]] && grep -qE '"(complete|skipped)"' "$status"; then
      echo "[$(date +%T)] skip $config c=$c (done)"; continue
    fi
    echo "[$(date +%T)] start $config c=$c"
    "$python_bin" bench.py --campaign "$campaign" --config "$config" --concurrency "$c" \
      > "$out/$config.c$c.log" 2>&1 \
      && echo "[$(date +%T)] done $config c=$c" \
      || echo "[$(date +%T)] FAILED $config c=$c: $(grep -E 'Error|error' "$out/$config.c$c.log" | tail -1 | cut -c1-200)"
  done
  "$python_bin" analyze.py "$out" > /dev/null 2>&1 || true
  # Small disks: drop per-config torch.compile artifacts once all levels ran.
  [[ -n "${CLEAN_COMPILE_CACHE:-}" ]] && rm -rf "${VLLM_CACHE_ROOT:-$HOME/.cache/vllm}/torch_compile_cache"
done
"$python_bin" analyze.py "$out"
echo "ALL_DONE $out"
