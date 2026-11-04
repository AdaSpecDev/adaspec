#!/usr/bin/env bash
#SBATCH --job-name=adaspec-sweep
#SBATCH --partition=GPU-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=h100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/ocean/projects/cis260267p/jyo/adaspec/slurm-logs/sweep-%j.log
set -euo pipefail
export ADASPEC_STORAGE=/ocean/projects/cis260267p/jyo/adaspec
export HF_HOME="$ADASPEC_STORAGE/cache/huggingface"
export UV_CACHE_DIR="$ADASPEC_STORAGE/cache/uv"
export OMP_NUM_THREADS=4
export PATH="$ADASPEC_STORAGE/.venv/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$ADASPEC_STORAGE/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:$ADASPEC_STORAGE/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"
cd "$ADASPEC_STORAGE/code/adaspec"
python_bin="$ADASPEC_STORAGE/.venv/bin/python"
"$python_bin" experiments/psc_pilot/patch_timing.py "$ADASPEC_STORAGE/vllm"
campaign="swebench-sweep-v1"
mkdir -p "$ADASPEC_STORAGE/runs/$campaign"
strategy="$1"; k="${2:-3}"
exec "$python_bin" experiments/swebench_sweep/collect_sweep.py --campaign "$campaign" --strategy "$strategy" --k "$k"
