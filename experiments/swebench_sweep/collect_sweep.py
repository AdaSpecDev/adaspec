"""Sweep: run one strategy (target_only or fixed K) over frozen batch plans."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from uuid import uuid4


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def emit(stream, record):
    stream.write(json.dumps(record) + "\n")
    stream.flush()


def close_worker(worker):
    return worker.model_runner.batch_inspector.close(timeout=30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", choices=["target_only", "fixed_k"], required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    root = Path(os.environ["ADASPEC_STORAGE"])
    data = root / "data/pilot-v1"
    label = "target_only" if args.strategy == "target_only" else f"fixed_k{args.k}"
    run_id = f"{label}-{uuid4().hex}"
    run = root / "runs" / args.campaign / run_id
    run.mkdir(parents=True)
    os.environ["VLLM_BATCH_INSPECT_DIR"] = str(run / "raw")
    os.environ["VLLM_BATCH_INSPECT_TIMING"] = "1"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.worker.batch_inspect import close_statistics_loggers

    models = json.loads((data / "models.json").read_text())
    plans_doc = json.loads((data / "sweep_plans.json").read_text())
    plans = plans_doc["groups"]
    prompts = {p["prompt_id"]: p for p in map(json.loads, (data / "prompts.jsonl").read_text().splitlines())}
    max_bs = max(g["batch_size"] for g in plans)
    max_len = max(max(g["lengths"]) for g in plans) + args.max_tokens + 16
    engine_args = dict(
        model=models["paths"]["target"], tokenizer=models["paths"]["target"],
        dtype="bfloat16", tensor_parallel_size=1, max_model_len=max_len,
        max_num_seqs=max_bs, max_num_batched_tokens=max(32768, max(sum(g['lengths']) for g in plans)),
        gpu_memory_utilization=0.85, enforce_eager=True, async_scheduling=False,
        enable_prefix_caching=False, enable_chunked_prefill=False,
        disable_log_stats=False, seed=42, attention_backend="FLASH_ATTN",
    )
    if args.strategy == "fixed_k":
        engine_args["speculative_config"] = {
            "method": "draft_model", "model": models["paths"]["draft"],
            "num_speculative_tokens": args.k,
        }
    manifest = {
        "schema_version": 1, "run_id": run_id, "engine_instance_id": run_id,
        "campaign": args.campaign, "strategy": label,
        "strategy_params": {"k": args.k if args.strategy == "fixed_k" else None},
        "slurm_job_id": os.getenv("SLURM_JOB_ID"), "started_at_unix": time.time(),
        "engine_args": json.loads(json.dumps(engine_args)), "model_revisions": models["config"],
        "vllm_commit": subprocess.check_output(["git", "-C", str(root / "vllm"), "rev-parse", "HEAD"], text=True).strip(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "gpu_count": torch.cuda.device_count(),
        "scope": "shared-node sweep; pattern mining, not isolated benchmark",
        "sampling": {"temperature": 0, "max_tokens": args.max_tokens, "ignore_eos": True, "seed": 42},
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "plans_doc": {k: v for k, v in plans_doc.items() if k != "groups"},
        "batch_plans": plans,
    }
    dump(run / "manifest.json", manifest)
    (run / "vllm.patch").write_text(subprocess.check_output(["git", "-C", str(root / "vllm"), "diff"], text=True))
    (run / "nvidia-smi.txt").write_text(subprocess.check_output(["nvidia-smi"], text=True))
    llm = None
    dump(run / "status.json", {"status": "starting"})
    try:
        started = time.perf_counter()
        llm = LLM(**engine_args)
        manifest["model_start_seconds"] = time.perf_counter() - started
        dump(run / "manifest.json", manifest)
        engine = llm.llm_engine
        params = SamplingParams(temperature=0, max_tokens=args.max_tokens, ignore_eos=True, seed=42, output_kind=RequestOutputKind.DELTA)
        with (run / "request_map.jsonl").open("w") as mapping, (run / "outputs.jsonl").open("w") as outputs, (run / "trials.jsonl").open("w") as trials:
            for repeat in [-1] + list(range(args.repeats)):
                ordered = plans if repeat != args.repeats - 1 else list(reversed(plans))
                for group in ordered:
                    trial_id = f"{group['batch_plan_id']}/{label}/{repeat}"
                    trial_start = time.perf_counter()
                    emit(trials, {"type": "start", "trial_id": trial_id, "batch_plan_id": group["batch_plan_id"], "family": group["family"], "batch_size": group["batch_size"], "long_count": group["long_count"], "repeat": repeat, "is_warmup": repeat == -1, "time_unix": time.time()})
                    request_ids = set()
                    for position, prompt_id in enumerate(group["prompt_ids"]):
                        external = f"{run_id}/{repeat}/{group['family']}/{position}"
                        request_ids.add(external)
                        row = {"run_id": run_id, "trial_id": trial_id, "batch_plan_id": group["batch_plan_id"], "request_id": external, "prompt_id": prompt_id, "position": position, "is_warmup": repeat == -1}
                        emit(mapping, {"type": "planned", **row})
                        internal = engine.add_request(external, {"prompt_token_ids": prompts[prompt_id]["prompt_token_ids"]}, params)
                        emit(mapping, {"type": "registered", "internal_request_id": internal, **row})
                    completed = set()
                    while engine.has_unfinished_requests():
                        call_start = time.perf_counter_ns()
                        step_outputs = engine.step()
                        received = time.perf_counter_ns()
                        for output in step_outputs:
                            for completion in output.outputs:
                                emit(outputs, {
                                    "request_id": output.request_id, "trial_id": trial_id,
                                    "token_ids": completion.token_ids, "text": completion.text,
                                    "finish_reason": completion.finish_reason, "finished": output.finished,
                                    "frontend_step_call_start_ns": call_start, "received_monotonic_ns": received,
                                    "received_unix": time.time(),
                                })
                            if output.finished:
                                completed.add(output.request_id)
                    if completed != request_ids:
                        raise RuntimeError(f"Missing finished requests: {request_ids - completed}")
                    emit(trials, {"type": "complete", "trial_id": trial_id, "elapsed_seconds": time.perf_counter() - trial_start})
        llm.llm_engine.do_log_stats()
        if not all(llm.collective_rpc(close_worker)):
            raise RuntimeError("Worker log drain incomplete")
        if not close_statistics_loggers():
            raise RuntimeError("Statistics drain incomplete")
        engine.engine_core.shutdown()
        llm = None
        dump(run / "status.json", {"status": "collected", "ended_at_unix": time.time()})
        print(f"COLLECTED {run}", flush=True)
    except BaseException:
        dump(run / "status.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise
    finally:
        if llm is not None:
            try:
                llm.collective_rpc(close_worker)
                close_statistics_loggers()
                llm.llm_engine.engine_core.shutdown()
            except Exception:
                (run / "shutdown_error.txt").write_text(traceback.format_exc())


if __name__ == "__main__":
    main()
