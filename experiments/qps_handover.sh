#!/usr/bin/env bash
# Local RunPod lifecycle helper. GPU commands are explicit; no auto-start.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
pod_id=${ADASPEC_POD_ID:-nnkh664kmav1gy}
runpodctl=${RUNPODCTL:-/Users/justin/.local/bin/runpodctl}
ssh_key=${ADASPEC_SSH_KEY:-/Users/justin/.runpod/ssh/runpodctl-ssh-key}
known_hosts=${ADASPEC_KNOWN_HOSTS:-/tmp/adaspec-qps-known-hosts-20261203}
remote_dir=${ADASPEC_REMOTE_DIR:-/workspace/adaspec-validation}
vllm_checkout=${ADASPEC_VLLM:-$here/../../vllm}

usage() {
    cat <<'EOF'
Usage: bash experiments/qps_handover.sh COMMAND

  status       Show pod state and $2.19/hour GPU cost. Safe to run repeatedly.
  check        Run local Python and shell checks. Does not start the pod.
  sync         Copy changed harness files and the vLLM patch to the stopped/running pod.
  smoke        Start the pod, upload code, run a short CPU/GPU smoke check.
  resume DIR   Resume a GPU suite into existing remote result directory DIR.
  stop         Stop the pod and verify EXITED/stopped. Safe to run repeatedly.
  ssh          Print the SSH command (does not start or stop the pod).

Overrides: ADASPEC_POD_ID, ADASPEC_REMOTE_DIR, ADASPEC_VLLM, RUNPODCTL,
ADASPEC_SSH_KEY, ADASPEC_KNOWN_HOSTS. Read HANDOVER_QPS_A100.md first.
EOF
}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
require_files() {
    [[ -x "$runpodctl" ]] || die "runpodctl not found: $runpodctl"
    [[ -r "$ssh_key" ]] || die "SSH key not found: $ssh_key"
    command -v jq >/dev/null || die "jq is required"
}
pod_json() { "$runpodctl" pod get "$pod_id"; }
pod_state() { pod_json | jq -r '"desired=" + .desiredStatus + " runtime=" + .runtimeStatus + " cost=$" + (.costPerHr|tostring) + "/hr"'; }

ssh_command() {
    pod_json | jq -r --arg key "$ssh_key" --arg hosts "$known_hosts" \
        '"ssh -i \($key) -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=\($hosts) -p \(.ssh.port // .ports[0].publicPort) root@\(.ssh.ip // .publicIp)"'
}

run_ssh() {
    local connection
    connection=$(pod_json | jq -r '.ssh | "\(.ip) \(.port)"')
    [[ "$connection" != "null null" ]] || die "No SSH endpoint; is the pod running?"
    read -r host port <<< "$connection"
    ssh -i "$ssh_key" -o IdentitiesOnly=yes -o BatchMode=yes \
        -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$known_hosts" \
        -p "$port" "root@$host" "$@"
}

check() {
    local python="$vllm_checkout/.venv/bin/python"
    [[ -x "$python" ]] || die "Missing $python; see handover environment setup"
    PYTHONPYCACHEPREFIX=/tmp/adaspec-qps-pycache "$python" \
        -m pytest "$here/test_qps_controller.py" -q -p no:cacheprovider
    PYTHONPYCACHEPREFIX=/tmp/adaspec-qps-pycache "$python" -m py_compile \
        "$here/qps_controller.py" "$here/validate_qps.py" "$here/summarize_validation.py"
    # Compilation alone cannot catch undefined harness classes.
    rg -n 'class (OfferedSignals|OracleController)' "$here/validate_qps.py" >/dev/null || \
        die "validate_qps.py still lacks OfferedSignals/OracleController; do not start GPU"
    bash -n "$here/qps_handover.sh"
    printf 'Local checks passed. Inspect unit tests and harness behavior before GPU use.\n'
}

sync_files() {
    run_ssh "mkdir -p '$remote_dir/experiments'"
    local connection host port
    connection=$(pod_json | jq -r '.ssh | "\(.ip) \(.port)"')
    read -r host port <<< "$connection"
    scp -i "$ssh_key" -o IdentitiesOnly=yes -o BatchMode=yes \
        -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$known_hosts" \
        -P "$port" "$here/qps_controller.py" "$here/validate_qps.py" \
        "$here/summarize_validation.py" "$here/calibrate_a100.py" \
        "$here/run_a100_updated.sh" "$here/qps_controller.md" \
        "root@$host:$remote_dir/"
    git -C "$vllm_checkout" diff --binary -- \
        vllm/v1/core/sched/scheduler.py \
        vllm/v1/spec_decode/dynamic/controller.py \
        vllm/v1/spec_decode/dynamic/state_machine.py \
        > /tmp/adaspec-qps-vllm.patch
    scp -i "$ssh_key" -o IdentitiesOnly=yes -o BatchMode=yes \
        -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$known_hosts" \
        -P "$port" /tmp/adaspec-qps-vllm.patch "root@$host:$remote_dir/"
}

start_ready() {
    "$runpodctl" pod start "$pod_id"
    printf 'Waiting for SSH; GPU billing may have started.\n'
    for _ in {1..60}; do
        if run_ssh true 2>/dev/null; then return; fi
        sleep 5
    done
    die "Pod did not become SSH-ready; run stop now if no run is intended"
}

case ${1:-} in
    status) require_files; pod_state ;;
    check) check ;;
    sync) require_files; sync_files ;;
    smoke)
        require_files
        check
        start_ready
        sync_files
        run_ssh "cd '$remote_dir' && export HF_HOME=/workspace/.cache/huggingface VLLM_LOGGING_LEVEL=ERROR PYTHONUNBUFFERED=1 && export LD_LIBRARY_PATH=\"\$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:\${LD_LIBRARY_PATH:-}\" && .venv/bin/python -u -X faulthandler validate_qps.py --cases cases.json --output results-handover-smoke --skip-correctness --repeats 1 --allow-output-differences --scenarios rate_change --modes dynamic --offered-signals --smoke-only"
        printf 'Smoke returned. Run stop now unless a GPU suite is actively running.\n'
        ;;
    resume)
        [[ ${2:-} =~ ^[A-Za-z0-9_.-]+$ ]] || die "resume needs a remote result directory name"
        require_files
        check
        start_ready
        sync_files
        run_ssh "cd '$remote_dir' && export HF_HOME=/workspace/.cache/huggingface VLLM_LOGGING_LEVEL=ERROR PYTHONUNBUFFERED=1 && export LD_LIBRARY_PATH=\"\$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:\${LD_LIBRARY_PATH:-}\" && .venv/bin/python -u -X faulthandler validate_qps.py --cases cases.json --output '$2' --skip-correctness --resume --allow-output-differences --offered-signals"
        ;;
    stop)
        require_files
        "$runpodctl" pod stop "$pod_id"
        pod_json | jq -e '.desiredStatus == "EXITED" and .runtimeStatus == "stopped"' >/dev/null || \
            die "Pod is not confirmed stopped; inspect runpodctl pod get $pod_id"
        pod_state
        ;;
    ssh) require_files; ssh_command ;;
    *) usage; [[ $# -eq 0 ]] || exit 2 ;;
esac
