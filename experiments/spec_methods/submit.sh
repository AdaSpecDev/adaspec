#!/usr/bin/env bash
# Usage (on a Bridges-2 login node, from the repo root):
#   bash experiments/spec_methods/submit.sh            # prepare + full sweep + analysis
#   SKIP_PREPARE=1 bash experiments/spec_methods/submit.sh
#   CONFIGS="0,10-14" bash experiments/spec_methods/submit.sh   # subset of array indices
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export ADASPEC_STORAGE="${ADASPEC_STORAGE:-/ocean/projects/cis260267p/$USER/adaspec}"
export CAMPAIGN="${CAMPAIGN:-spec-methods-$(date +%Y%m%d-%H%M)}"
mkdir -p "$ADASPEC_STORAGE/slurm-logs" "$ADASPEC_STORAGE/runs/$CAMPAIGN"
n=$(grep -c . <(cd "$here" && python3 grid.py --ids))
dep=()
if [[ -z "${SKIP_PREPARE:-}" ]]; then
  prep=$(sbatch --parsable --export=ALL "$here/prepare.sbatch")
  dep=(--dependency=afterok:$prep)
  echo "prepare job $prep"
fi
sweep=$(sbatch --parsable --export=ALL "${dep[@]}" --array="${CONFIGS:-0-$((n - 1))}" "$here/sweep.sbatch")
echo "sweep array $sweep ($n configs) campaign=$CAMPAIGN"
analyze=$(sbatch --parsable --export=ALL --dependency=afterany:$sweep --partition=RM-shared \
  --ntasks=1 --cpus-per-task=2 --mem=4000M --time=00:20:00 \
  --output="$ADASPEC_STORAGE/slurm-logs/spec-analyze-%j.log" \
  --wrap="cd $here && $ADASPEC_STORAGE/.venv/bin/python analyze.py $ADASPEC_STORAGE/runs/$CAMPAIGN")
echo "analyze job $analyze -> $ADASPEC_STORAGE/runs/$CAMPAIGN/{runs.csv,requests.csv,sanity_report.md}"
