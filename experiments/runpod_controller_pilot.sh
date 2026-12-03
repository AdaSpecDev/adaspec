#!/usr/bin/env bash
# Run locally to generate one pasteable command for an existing RunPod shell.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
checkout="$here/../../vllm"
controller_commit=af696ee2a7fffbb1c3330da9bda92fe95c998f3c
base_commit=$(git -C "$checkout" rev-parse "$controller_commit^")
resume_dir=${1:-}
action=${2:-}
fresh_training=false
fresh_qps=
if [[ $# -eq 1 && "$resume_dir" == --training-data ]]; then
    fresh_training=true
    resume_dir=
elif [[ $# -eq 1 && "$resume_dir" =~ ^--serving-qps-(grid|diagnose)$ ]]; then
    fresh_qps=$resume_dir
    resume_dir=
fi
if [[ $# -gt 2 ]] || [[ -n "$resume_dir" && ! "$resume_dir" =~ ^/workspace/adaspec-controller\.[A-Za-z0-9]+$ ]] ||
   [[ -n "$action" && ( -z "$resume_dir" || ! "$action" =~ ^--(check|sweep|sweep-eagle3|training-data|serving-sweep|serving-high-concurrency|serving-qps-grid|serving-qps-diagnose)$ ) ]]; then
    printf 'Usage: bash %s [--training-data | --serving-qps-grid | --serving-qps-diagnose | remote pilot directory [action]]\n' "$0" >&2
    exit 2
fi

emit_training_sweep() {
    cat <<'TRAINING_SWEEP'
for mode in k0 k1 k2 k3; do
    printf '\nCollecting training data for %s\n' "$mode"
    "$python" "$pilot" "$mode" "$results/$mode.json" \
        --cases "$cases" --eagle3 --training
done
"$python" "$trainer" "$results" "$results/trained-tree.json"
printf '\nTraining data and tree saved under %s/%s\n' "$PWD" "$results"
TRAINING_SWEEP
}

emit_serving_sweep() {
    cat <<'SERVING'
cases=results/eagle3-serving/cases.json
if [[ ! -r "$cases" ]]; then
    cases="$results/cases.json"
    if [[ ! -r "$cases" ]]; then
        "${serving[@]}" prepare "$cases"
    fi
fi
actions=$("${serving[@]}" actions)
while IFS= read -r k; do
    if [[ ! -s "$results/k$k.json" ]]; then
        "${serving[@]}" collect "$k" "$cases" "$results/k$k.json"
    fi
done <<< "$actions"
"${serving[@]}" summarize "$results"
printf '\nServing results saved under %s/%s\n' "$PWD" "$results"
SERVING
}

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
        --serving-sweep)
            printf '%s\n' 'results=results/eagle3-serving-k10-headroom'
            ;;
        --serving-high-concurrency)
            printf '%s\n' 'results=results/eagle3-serving-k10-high-concurrency'
            ;;
        --serving-qps-grid)
            printf '%s\n' 'results=results/eagle3-qps-grid'
            ;;
        --serving-qps-diagnose)
            printf '%s\n' 'results=results/eagle3-qps-diagnose'
            ;;
    esac
    cat <<'CHECK_START'
test -x .venv/bin/python
mkdir -p "$results"
cat > "$results/controller_pilot.py" <<'ADASPEC_PYTHON'
CHECK_START
    cat "$here/controller_pilot.py"
    cat <<'CHECK_END'
ADASPEC_PYTHON
export CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_LOGGING_LEVEL=ERROR
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
CHECK_END
    if [[ "$action" != --serving-* ]]; then
        printf '%s\n' 'cases=results/swe-bench-cases.json' 'test -r "$cases"'
    fi
    if [[ "$action" == --sweep* ]]; then
        cat <<'SWEEP'
for mode in target-only k0 k1 k2 k3; do
    .venv/bin/python "$results/controller_pilot.py" "$mode" "$results/$mode.json" \
        --cases "$cases" --single-batch "${draft_args[@]}"
done
.venv/bin/python "$results/controller_pilot.py" summarize "$results"
SWEEP
    elif [[ "$action" == --training-data ]]; then
        printf '%s\n' 'cat > "$results/decision_tree_controller.py" <<'"'"'ADASPEC_TRAINER'"'"''
        cat "$here/decision_tree_controller.py"
        printf '%s\n' ADASPEC_TRAINER
        printf '%s\n' 'cat > "$results/history.patch" <<'"'"'ADASPEC_HISTORY'"'"''
        git -C "$checkout" diff "$controller_commit" -- \
            vllm/v1/core/sched/scheduler.py vllm/v1/spec_decode/dynamic/controller.py
        cat <<'TRAINING'
ADASPEC_HISTORY
python=.venv/bin/python
pilot="$results/controller_pilot.py"
trainer="$results/decision_tree_controller.py"
packages=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
patch="$PWD/$results/history.patch"
if ! git -C "$packages" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$packages" apply --check "$patch"
    git -C "$packages" apply "$patch"
fi
TRAINING
        emit_training_sweep
    elif [[ "$action" == --serving-* ]]; then
        printf '%s\n' 'cat > "$results/controller_serving.py" <<'"'"'ADASPEC_SERVING_PYTHON'"'"''
        cat "$here/controller_serving.py"
        printf '%s\n' ADASPEC_SERVING_PYTHON
        if [[ "$action" == --serving-qps-* ]]; then
            printf '%s\n' 'cat > "$results/controller_qps_sweep.py" <<'"'"'ADASPEC_QPS_PYTHON'"'"''
            cat "$here/controller_qps_sweep.py"
            printf '%s\n' ADASPEC_QPS_PYTHON
            if [[ "$action" == --serving-qps-diagnose ]]; then
                printf '%s\n' 'cat > "$results/controller_qps_diagnose.py" <<'"'"'ADASPEC_QPS_DIAG_PYTHON'"'"''
                cat "$here/controller_qps_diagnose.py"
                printf '%s\n' ADASPEC_QPS_DIAG_PYTHON 'serving=(.venv/bin/python "$results/controller_qps_diagnose.py")'
            else
                printf '%s\n' 'serving=(.venv/bin/python "$results/controller_qps_sweep.py")'
            fi
        else
            printf '%s\n' 'serving=(.venv/bin/python "$results/controller_serving.py")'
            if [[ "$action" == --serving-high-concurrency ]]; then
                printf '%s\n' 'serving+=(--high-concurrency)'
            fi
        fi
        emit_serving_sweep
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
bundle_files=(controller.patch controller_pilot.py base-commit bootstrap.sh)
patch_revisions=("$base_commit" "$controller_commit")
if "$fresh_training"; then
    patch_revisions=("$base_commit")
    cp -- "$here/decision_tree_controller.py" "$bundle/"
    bundle_files+=(decision_tree_controller.py)
elif [[ -n "$fresh_qps" ]]; then
    patch_revisions=("$base_commit")
    cp -- "$here/controller_serving.py" "$here/controller_qps_sweep.py" "$bundle/"
    bundle_files+=(controller_serving.py controller_qps_sweep.py)
    if [[ "$fresh_qps" == --serving-qps-diagnose ]]; then
        cp -- "$here/controller_qps_diagnose.py" "$bundle/"
        bundle_files+=(controller_qps_diagnose.py)
    fi
fi
git -C "$checkout" diff --binary "${patch_revisions[@]}" -- \
    vllm/v1/core/sched/scheduler.py \
    vllm/v1/spec_decode/dynamic/controller.py > "$bundle/controller.patch"
cp -- "$here/controller_pilot.py" "$bundle/"
printf '%s\n' "$base_commit" > "$bundle/base-commit"

cat > "$bundle/bootstrap.sh" <<'RUNPOD'
#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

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
RUNPOD

if [[ -n "$fresh_qps" ]]; then
    if [[ "$fresh_qps" == --serving-qps-diagnose ]]; then
        printf '%s\n' 'results=results/eagle3-qps-diagnose' \
            'serving=("$python" controller_qps_diagnose.py)' >> "$bundle/bootstrap.sh"
    else
        printf '%s\n' 'results=results/eagle3-qps-grid' \
            'serving=("$python" controller_qps_sweep.py)' >> "$bundle/bootstrap.sh"
    fi
    cat >> "$bundle/bootstrap.sh" <<'RUNPOD_QPS'
mkdir -p "$results"
if [[ ! -r results/eagle3-serving/cases.json && ! -r "$results/cases.json" ]]; then
    uv pip install --python "$python" pyarrow
fi
RUNPOD_QPS
    emit_serving_sweep >> "$bundle/bootstrap.sh"
elif "$fresh_training"; then
    cat >> "$bundle/bootstrap.sh" <<'RUNPOD_TRAINING'
results=results/eagle3-tree-training
cases=results/swe-bench-cases.json
pilot=controller_pilot.py
trainer=decision_tree_controller.py
mkdir -p "$results"
if [[ ! -f "$cases" ]]; then
    uv pip install --python "$python" pyarrow
    "$python" "$pilot" prepare "$cases"
fi
RUNPOD_TRAINING
    emit_training_sweep >> "$bundle/bootstrap.sh"
else
    cat >> "$bundle/bootstrap.sh" <<'RUNPOD_PILOT'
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
RUNPOD_PILOT
fi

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
    "${bundle_files[@]}" | base64 | fold -w 76
cat <<'PAYLOAD_END'
ADASPEC_BUNDLE
bash "$work/bootstrap.sh" 2>&1 | tee -a "$work/run.log"
ADASPEC_RUNPOD
PAYLOAD_END
