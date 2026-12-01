#!/usr/bin/env bash
# Run locally to generate one pasteable command for an existing RunPod shell.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
checkout="$here/../../vllm"
controller_commit=af696ee2a7fffbb1c3330da9bda92fe95c998f3c
base_commit=$(git -C "$checkout" rev-parse "$controller_commit^")
resume_dir=${1:-}
action=${2:-}
if [[ $# -gt 2 ]] || [[ -n "$resume_dir" && ! "$resume_dir" =~ ^/workspace/adaspec-controller\.[A-Za-z0-9]+$ ]] ||
   [[ -n "$action" && ( -z "$resume_dir" || ! "$action" =~ ^--(check|sweep|sweep-eagle3|training-data)$ ) ]]; then
    printf 'Usage: bash %s [remote pilot directory [--check|--sweep|--sweep-eagle3|--training-data]]\n' "$0" >&2
    exit 2
fi

if [[ -n "$action" ]]; then
    printf '%s\n' "bash <<'ADASPEC_RUNPOD'" 'set -euo pipefail'
    printf 'cd -- %q\n' "$resume_dir"
    case "$action" in
        --sweep-eagle3)
            printf '%s\n' 'results=results/qwen3-8b-eagle3-k-sweep' 'draft_args=(--eagle3)'
            ;;
        --sweep)
            printf '%s\n' 'results=results/qwen3-8b-k-sweep' 'draft_args=()'
            ;;
        --check)
            printf '%s\n' 'results=results/controller-check'
            ;;
        --training-data)
            printf '%s\n' 'results=results/eagle3-tree-training'
            ;;
    esac
    cat <<'CHECK_START'
test -x .venv/bin/python
cases=results/swe-bench-cases.json
test -r "$cases"
mkdir -p "$results"
cat > "$results/controller_pilot.py" <<'ADASPEC_PYTHON'
CHECK_START
    cat "$here/controller_pilot.py"
    cat <<'CHECK_END'
ADASPEC_PYTHON
export CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_LOGGING_LEVEL=ERROR
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
CHECK_END
    if [[ "$action" == --sweep* ]]; then
        cat <<'SWEEP'
for mode in target-only k0 k1 k2 k3; do
    .venv/bin/python "$results/controller_pilot.py" "$mode" "$results/$mode.json" \
        --cases "$cases" --single-batch "${draft_args[@]}"
done
.venv/bin/python "$results/controller_pilot.py" summarize "$results"
SWEEP
    elif [[ "$action" == --training-data ]]; then
        printf '%s\n' 'cat > "$results/history.patch" <<'"'"'ADASPEC_HISTORY'"'"''
        git -C "$checkout" diff "$controller_commit" -- \
            vllm/v1/core/sched/scheduler.py vllm/v1/spec_decode/dynamic/controller.py
        cat <<'TRAINING'
ADASPEC_HISTORY
packages=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
patch="$PWD/$results/history.patch"
if ! git -C "$packages" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$packages" apply --check "$patch"
    git -C "$packages" apply "$patch"
fi
for mode in k0 k1 k2 k3; do
    .venv/bin/python "$results/controller_pilot.py" "$mode" "$results/$mode.json" \
        --cases "$cases" --eagle3 --training
done
printf '\nTraining data saved under %s/%s\n' "$PWD" "$results"
TRAINING
    else
        cat <<'CHECK'
baseline=results/diagnostic-pinned/target-only.json
test -r "$baseline"
.venv/bin/python "$results/controller_pilot.py" smoke "$results/check.json" \
    --cases "$cases" --baseline "$baseline"
CHECK
    fi
    printf '%s\n' ADASPEC_RUNPOD
    exit
fi

bundle=$(mktemp -d)
trap 'rm -rf -- "$bundle"' EXIT
git -C "$checkout" diff --binary "$base_commit" "$controller_commit" -- \
    vllm/v1/core/sched/scheduler.py \
    vllm/v1/spec_decode/dynamic/controller.py > "$bundle/controller.patch"
cp -- "$here/controller_pilot.py" "$bundle/"
printf '%s\n' "$base_commit" > "$bundle/base-commit"

cat > "$bundle/bootstrap.sh" <<'RUNPOD'
#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec > >(tee -a run.log) 2>&1

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if ! command -v uv >/dev/null; then
    curl -fsSL https://astral.sh/uv/install.sh -o install-uv.sh
    UV_INSTALL_DIR="$PWD/bin" UV_NO_MODIFY_PATH=1 sh install-uv.sh
    export PATH="$PWD/bin:$PATH"
fi

export CUDA_VISIBLE_DEVICES=0
# The greedy pilot does not need FlashInfer's optional sampling JIT.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/.cache/uv}"
base=$(cat base-commit)
backend=${ADASPEC_TORCH_BACKEND:-cu129}
python="$PWD/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    uv venv --python 3.12 .venv
fi
if ! "$python" -c 'from importlib.metadata import version; version("vllm")' 2>/dev/null; then
    uv pip install --python "$python" --torch-backend "$backend" 'vllm==0.32.0'
fi
"$python" - "$base" <<'PY'
from importlib.metadata import version
import sys

installed = version("vllm")
if installed != "0.32.0" and f"g{sys.argv[1][:7]}" not in installed:
    raise SystemExit(f"No controller patch verified against vLLM {installed}")
print(f"Using installed vLLM {installed}", flush=True)
PY
packages=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
if ! git -C "$packages" apply --reverse --check "$PWD/controller.patch" 2>/dev/null; then
    git -C "$packages" apply --check "$PWD/controller.patch"
    git -C "$packages" apply "$PWD/controller.patch"
fi

results=results/qwen3-8b
cases=results/swe-bench-cases.json
mkdir -p "$results"
"$python" controller_pilot.py smoke "$results/smoke.json"
if [[ ! -f "$cases" ]]; then
    uv pip install --python "$python" pyarrow
    "$python" controller_pilot.py prepare "$cases"
fi
for mode in target-only k0 k1 k2 k3; do
    printf '\nRunning %s\n' "$mode"
    "$python" controller_pilot.py "$mode" "$results/$mode.json" --cases "$cases"
done
"$python" controller_pilot.py summarize "$results"
printf '\nResults saved under %s/%s\n' "$PWD" "$results"
RUNPOD

cat <<'PAYLOAD_START'
bash <<'ADASPEC_RUNPOD'
set -euo pipefail
PAYLOAD_START
if [[ -n "$resume_dir" ]]; then
    printf 'work=%q\ntest -d "$work"\n' "$resume_dir"
else
    printf '%s\n' 'work=$(mktemp -d /workspace/adaspec-controller.XXXXXX)'
fi
cat <<'PAYLOAD_ARCHIVE'
printf 'AdaSpec pilot directory: %s\n' "$work"
base64 -d <<'ADASPEC_BUNDLE' | tar -xzf - -C "$work"
PAYLOAD_ARCHIVE
COPYFILE_DISABLE=1 tar --format ustar -czf - -C "$bundle" \
    controller.patch controller_pilot.py base-commit bootstrap.sh | base64 | fold -w 76
cat <<'PAYLOAD_END'
ADASPEC_BUNDLE
bash "$work/bootstrap.sh"
ADASPEC_RUNPOD
PAYLOAD_END
