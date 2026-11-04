#!/usr/bin/env bash
#SBATCH --job-name=adaspec-pilot
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/ocean/projects/cis260267p/jyo/adaspec/slurm-logs/collect-%j.log
set -euo pipefail
export ADASPEC_STORAGE=/ocean/projects/cis260267p/jyo/adaspec
export HF_HOME="$ADASPEC_STORAGE/cache/huggingface"
export UV_CACHE_DIR="$ADASPEC_STORAGE/cache/uv"
export OMP_NUM_THREADS=4
export PATH="$HOME/.local/bin:$PATH"
cd "$ADASPEC_STORAGE/code/adaspec"
python_bin="$ADASPEC_STORAGE/.venv/bin/python"
"$python_bin" experiments/psc_pilot/patch_timing.py "$ADASPEC_STORAGE/vllm"
campaign="swebench-pilot-$SLURM_JOB_ID"
mkdir -p "$ADASPEC_STORAGE/runs/$campaign"
uv pip freeze --python "$python_bin" > "$ADASPEC_STORAGE/runs/$campaign/environment.txt"
srun "$python_bin" experiments/psc_pilot/collect.py --campaign "$campaign" --strategy target_only
srun "$python_bin" experiments/psc_pilot/collect.py --campaign "$campaign" --strategy fixed_k3
"$python_bin" experiments/psc_pilot/validate.py "$ADASPEC_STORAGE/runs/$campaign"
