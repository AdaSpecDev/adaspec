"""Run one speculator config at one concurrency over the frozen SWE-bench sample.

Keeps exactly `concurrency` requests in flight (closed loop) on one engine and
records per-request latency/TTFT/tokens plus vLLM's spec-decode counters. At
concurrency 1 the counters are diffed around each request, which gives exact
per-request acceptance metrics on vLLM builds without
--per-request-spec-decode-metrics.
"""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from grid import GRID, resolve

SPEC_NAMES = {
    "vllm:spec_decode_num_drafts": "drafts",
    "vllm:spec_decode_num_draft_tokens": "draft_tokens",
    "vllm:spec_decode_num_accepted_tokens": "accepted",
}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def spec_counters(llm):
    totals = {"drafts": 0, "draft_tokens": 0, "accepted": 0, "per_pos": []}
    for metric in llm.get_metrics():
        name = metric.name.removesuffix("_total")
        if name in SPEC_NAMES:
            totals[SPEC_NAMES[name]] += metric.value
        elif name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            values = list(metric.values)
            pos = totals["per_pos"]
            pos.extend([0] * (len(values) - len(pos)))
            for i, v in enumerate(values):
                pos[i] += v
    return totals


def diff(after, before):
    out = {key: after[key] - before[key] for key in ("drafts", "draft_tokens", "accepted")}
    width = max(len(after["per_pos"]), len(before["per_pos"]))
    pad = lambda v: list(v) + [0] * (width - len(v))
    out["per_pos"] = [a - b for a, b in zip(pad(after["per_pos"]), pad(before["per_pos"]))]
    return out


def drive(llm, prompts, concurrency, params, tag, per_request_counters):
    """Closed-loop: keep `concurrency` requests in flight until all finish."""
    engine = llm.llm_engine
    pending, inflight, done = deque(prompts), {}, []
    while pending or inflight:
        while pending and len(inflight) < concurrency:
            prompt = pending.popleft()
            request_id = f"{tag}-{prompt['index']}"
            record = {"index": prompt["index"], "prompt_id": prompt["prompt_id"],
                      "instance_id": prompt["instance_id"], "repo": prompt["repo"],
                      "prompt_tokens": prompt["length"], "token_ids": [],
                      "start": time.perf_counter(), "first_token": None}
            if per_request_counters:
                record["_before"] = spec_counters(llm)
            engine.add_request(request_id, {"prompt_token_ids": prompt["prompt_token_ids"]}, params)
            inflight[request_id] = record
        outputs = engine.step()
        now = time.perf_counter()
        for output in outputs:
            record = inflight.get(output.request_id)
            if record is None:
                continue
            completion = output.outputs[0]
            if completion.token_ids and record["first_token"] is None:
                record["first_token"] = now
            record["token_ids"].extend(completion.token_ids)
            if output.finished:
                record["end"] = now
                record["finish_reason"] = completion.finish_reason
                if per_request_counters:
                    record["spec"] = diff(spec_counters(llm), record.pop("_before"))
                done.append(inflight.pop(output.request_id))
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, choices=sorted(GRID))
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enforce-eager", action="store_true")
    # FLASH_ATTN in the pinned fork build decodes ~12x slower than FLASHINFER/TRITON_ATTN
    # at batch 32 (175 vs 2262 tok/s on H100), so it is not the default.
    parser.add_argument("--attention-backend", default=os.getenv("ATTN_BACKEND", "FLASHINFER"))
    args = parser.parse_args()

    root = Path(os.environ["ADASPEC_STORAGE"])
    data = root / "data/spec-methods-v1"
    run = root / "runs" / args.campaign / args.config / f"c{args.concurrency}"
    run.mkdir(parents=True, exist_ok=True)
    entry = GRID[args.config]
    manifest = {"config_id": args.config, **entry, "concurrency": args.concurrency,
                "campaign": args.campaign, "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                "max_tokens": args.max_tokens, "temperature": args.temperature,
                "started_at_unix": time.time()}
    dump(run / "manifest.json", manifest)
    if entry["note"].startswith("SKIP"):
        dump(run / "status.json", {"status": "skipped", "reason": entry["note"]})
        print(f"SKIPPED {args.config}: {entry['note']}", flush=True)
        return

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    dump(run / "status.json", {"status": "starting"})
    llm = None
    try:
        import torch
        import vllm
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import RequestOutputKind

        models = json.loads((data / "models.json").read_text())
        prompts = [json.loads(line) for line in (data / "prompts.jsonl").read_text().splitlines()]
        warmup = [p for p in prompts if p["role"] == "warmup"]
        measured = [p for p in prompts if p["role"] == "measured"]
        spec = resolve(entry["spec"], models["paths"])
        # The drafter picks its own backend unless told (auto -> slow FLASH_ATTN).
        # DFlash needs non-causal attention, so it keeps the automatic choice.
        if spec and "model" in spec and spec["method"] != "dflash":
            spec.setdefault("attention_backend", args.attention_backend)
        engine_args = dict(
            model=models["paths"]["target"], tokenizer=models["paths"]["target"],
            dtype="bfloat16", tensor_parallel_size=1,
            max_model_len=max(p["length"] for p in prompts) + args.max_tokens + 64,
            max_num_seqs=args.concurrency, gpu_memory_utilization=0.85,
            enforce_eager=args.enforce_eager, enable_prefix_caching=False,
            disable_log_stats=False, seed=42, speculative_config=spec,
            attention_backend=args.attention_backend,
        )
        manifest.update({
            "engine_args": engine_args, "model_revisions": models["revisions"],
            "vllm_version": vllm.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "vllm_commit": subprocess.run(["git", "-C", str(root / "vllm"), "rev-parse", "HEAD"],
                                          capture_output=True, text=True).stdout.strip(),
            "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu",
                                          "--format=csv"], capture_output=True, text=True).stdout,
        })
        started = time.perf_counter()
        llm = LLM(**engine_args)
        manifest["model_start_seconds"] = time.perf_counter() - started
        resolved = llm.llm_engine.vllm_config
        manifest["resolved_speculative_config"] = str(resolved.speculative_config)
        manifest["async_scheduling"] = getattr(resolved.scheduler_config, "async_scheduling", None)
        dump(run / "manifest.json", manifest)

        params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens,
                                seed=42, output_kind=RequestOutputKind.DELTA)
        drive(llm, warmup, args.concurrency, params, "warmup", False)
        before = spec_counters(llm)
        wall_start = time.perf_counter()
        records = drive(llm, measured, args.concurrency, params, "m", args.concurrency == 1)
        wall = time.perf_counter() - wall_start
        totals = diff(spec_counters(llm), before)

        with (run / "requests.jsonl").open("w") as stream:
            for r in sorted(records, key=lambda r: r["index"]):
                stream.write(json.dumps({
                    "index": r["index"], "prompt_id": r["prompt_id"], "instance_id": r["instance_id"],
                    "repo": r["repo"], "prompt_tokens": r["prompt_tokens"],
                    "output_tokens": len(r["token_ids"]), "finish_reason": r["finish_reason"],
                    "latency_s": r["end"] - r["start"],
                    "ttft_s": (r["first_token"] or r["end"]) - r["start"],
                    "spec": r.get("spec"), "token_ids": r["token_ids"],
                }) + "\n")
        dump(run / "summary.json", {"wall_seconds": wall, "num_requests": len(records),
                                    "output_tokens": sum(len(r["token_ids"]) for r in records),
                                    "spec_totals": totals})
        dump(run / "status.json", {"status": "complete", "ended_at_unix": time.time()})
        print(f"COMPLETE {run} wall={wall:.1f}s", flush=True)
    except BaseException:
        dump(run / "status.json", {"status": "failed", "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
