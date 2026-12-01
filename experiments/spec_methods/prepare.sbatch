#!/usr/bin/env bash
#SBATCH --job-name=adaspec-spec-prepare
#SBATCH --partition=RM-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=14400M
#SBATCH --time=01:30:00
#SBATCH --output=/ocean/projects/cis260267p/%u/adaspec/slurm-logs/spec-prepare-%j.log
set -euo pipefail
export ADASPEC_STORAGE="${ADASPEC_STORAGE:-/ocean/projects/cis260267p/$USER/adaspec}"
export HF_HOME="$ADASPEC_STORAGE/cache/huggingface"
export UV_CACHE_DIR="$ADASPEC_STORAGE/cache/uv"
export PATH="$HOME/.local/bin:$PATH"
python_bin="$ADASPEC_STORAGE/.venv/bin/python"
cd "$ADASPEC_STORAGE/code/adaspec"
# pyarrow: SWE-bench parquet; arctic-inference: required by vLLM 0.22 suffix decoding.
uv pip install --python "$python_bin" 'pyarrow==19.0.1' 'arctic-inference==0.1.1'
cd experiments/spec_methods
"$python_bin" prepare.py
