#!/usr/bin/env bash
# One array task per speculator config; each task runs every concurrency level
# in a fresh engine process (suffix decoding's cross-request cache must not leak
# between levels). A failed level is recorded and the task moves on.
#SBATCH --job-name=adaspec-spec-sweep
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/ocean/projects/cis260267p/%u/adaspec/slurm-logs/spec-sweep-%A_%a.log
set -uo pipefail
export ADASPEC_STORAGE="${ADASPEC_STORAGE:-/ocean/projects/cis260267p/$USER/adaspec}"
export HF_HOME="$ADASPEC_STORAGE/cache/huggingface"
export OMP_NUM_THREADS=4
export LD_LIBRARY_PATH="$ADASPEC_STORAGE/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$ADASPEC_STORAGE/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"
python_bin="$ADASPEC_STORAGE/.venv/bin/python"
cd "$ADASPEC_STORAGE/code/adaspec/experiments/spec_methods"
campaign="${CAMPAIGN:?set CAMPAIGN}"
mapfile -t ids < <("$python_bin" grid.py --ids)
config="${ids[$SLURM_ARRAY_TASK_ID]}"
echo "config=$config campaign=$campaign"
for c in ${CONCURRENCY:-1 8 32}; do
  "$python_bin" bench.py --campaign "$campaign" --config "$config" --concurrency "$c" \
    || echo "FAILED $config c=$c (see status.json)"
done
