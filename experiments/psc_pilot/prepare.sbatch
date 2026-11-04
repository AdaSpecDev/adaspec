#!/usr/bin/env bash
#SBATCH --job-name=adaspec-prepare
#SBATCH --partition=RM-shared
#SBATCH --qos=low
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=14400M
#SBATCH --time=01:00:00
#SBATCH --output=/ocean/projects/cis260267p/jyo/adaspec/slurm-logs/prepare-%j.log
set -euo pipefail
export ADASPEC_STORAGE=/ocean/projects/cis260267p/jyo/adaspec
export HF_HOME="$ADASPEC_STORAGE/cache/huggingface"
export UV_CACHE_DIR="$ADASPEC_STORAGE/cache/uv"
export UV_PYTHON_INSTALL_DIR="$ADASPEC_STORAGE/python"
export PATH="$HOME/.local/bin:$PATH"
cd "$ADASPEC_STORAGE/code/adaspec"
bash setup.sh
uv pip install --python "$ADASPEC_STORAGE/.venv/bin/python" 'pyarrow==19.0.1'
"$ADASPEC_STORAGE/.venv/bin/python" experiments/psc_pilot/prepare.py
