"""AdaSpec K-grid: fixed drafter, K in 0..Kmax, concurrency x context-length bucket.

One engine per (drafter, K); every (bucket, concurrency) cell runs inside it, so
13 engine starts cover the whole grid. The best static K per concurrency is the
batch-size-lookup baseline (what vLLM's num_speculative_tokens_per_batch_size
encodes); the best K per (concurrency, bucket) is the context-aware oracle.
"""

import argparse
import json
import os
from pathlib import Path
import random
import time
import traceback

from bench import diff, drive, dump, spec_counters
from grid import DRAFTERS

DRAFTER_SPECS = {
    "draft0.6b": {"method": "draft_model", "model": "@qwen3_0p6b"},
    "eagle3": {"method": "eagle3", "model": "@redhat_eagle3"},
}
K_VALUES = (0, 1, 2, 3, 4, 5, 7)
CONCURRENCY = (1, 2, 4, 8, 16, 32, 64)
SHORT_MAX, LONG_MIN, LONG_MAX = 256, 1024, 4096


def buckets(prompts, seed=20261201):
    """Same short/long thresholds as swebench_sweep/prepare_sweep.py."""
    short = sorted((p for p in prompts if p["length"] <= SHORT_MAX), key=lambda p: p["prompt_id"])
    long = sorted((p for p in prompts if LONG_MIN <= p["length"] <= LONG_MAX), key=lambda p: p["prompt_id"])
    rng = random.Random(seed)
    rng.shuffle(short)
    rng.shuffle(long)
    mixed = [p for pair in zip(short, long) for p in pair]
    return {"short": short, "long": long, "mixed": mixed}


def requests_for(pool, concurrency, minimum=16, per_slot=4):
    """Enough requests to reach steady state; prompts reused cyclically if needed."""
    n = max(minimum, per_slot * concurrency)
    return [{"index": i, "prompt_id": pool[i % len(pool)]["prompt_id"],
             "instance_id": pool[i % len(pool)]["source_record_id"], "repo": pool[i % len(pool)]["repo"],
             "length": pool[i % len(pool)]["length"],
             "prompt_token_ids": pool[i % len(pool)]["prompt_token_ids"]} for i in range(n)]


def engine_ids():
    yield "none_k0"
    for drafter in DRAFTER_SPECS:
        for k in K_VALUES[1:]:
            yield f"{drafter}_k{k}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, choices=list(engine_ids()))
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--attention-backend", default=os.getenv("ATTN_BACKEND", "FLASHINFER"))
    args = parser.parse_args()
    root = Path(os.environ["ADASPEC_STORAGE"])
    out = root / "runs" / args.campaign / args.engine
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    models = json.loads((root / "data/spec-methods-v1/models.json").read_text())
    prompts = [json.loads(l) for l in (root / "data/pilot-v1/prompts.jsonl").read_text().splitlines()]
    pools = buckets(prompts)
    drafter, k = args.engine.rsplit("_k", 1)
    k = int(k)
    spec = None
    if k:
        spec = dict(DRAFTER_SPECS[drafter], num_speculative_tokens=k)
        spec["model"] = models["paths"][spec["model"][1:]]
        spec["attention_backend"] = args.attention_backend  # drafter would auto-pick slow FLASH_ATTN
    engine_args = dict(
        model=models["paths"]["target"], tokenizer=models["paths"]["target"], dtype="bfloat16",
        max_model_len=LONG_MAX + args.max_tokens + 64, max_num_seqs=max(CONCURRENCY),
        gpu_memory_utilization=0.85, enable_prefix_caching=False, disable_log_stats=False,
        seed=42, speculative_config=spec, attention_backend=args.attention_backend)
    manifest = {"engine": args.engine, "drafter": drafter, "k": k, "engine_args": engine_args,
                "vllm_version": vllm.__version__, "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(), "max_tokens": args.max_tokens,
                "buckets": {name: {"pool": len(pool), "mean_len": sum(p["length"] for p in pool) / len(pool)}
                            for name, pool in pools.items()},
                "drafter_revisions": {n: DRAFTERS.get(n) for n in ("redhat_eagle3",)},
                "started_at_unix": time.time()}
    dump(out / "manifest.json", manifest)
    started = time.perf_counter()
    llm = LLM(**engine_args)
    manifest["model_start_seconds"] = time.perf_counter() - started
    manifest["async_scheduling"] = getattr(llm.llm_engine.vllm_config.scheduler_config, "async_scheduling", None)
    dump(out / "manifest.json", manifest)
    params = SamplingParams(temperature=0, max_tokens=args.max_tokens, seed=42,
                            output_kind=RequestOutputKind.DELTA)
    drive(llm, requests_for(pools["mixed"], 4, minimum=8), 4, params, "warmup", False)
    for bucket, pool in pools.items():
        for c in CONCURRENCY:
            cell = out / f"{bucket}_c{c}"
            if (cell / "summary.json").exists():
                continue
            cell.mkdir(exist_ok=True)
            try:
                reqs = requests_for(pool, c)
                before = spec_counters(llm)
                t0 = time.perf_counter()
                done = drive(llm, reqs, c, params, f"{bucket}-c{c}", c == 1 and k > 0)
                wall = time.perf_counter() - t0
                totals = diff(spec_counters(llm), before)
                with (cell / "requests.jsonl").open("w") as stream:
                    for r in sorted(done, key=lambda r: r["index"]):
                        stream.write(json.dumps({
                            "index": r["index"], "prompt_id": r["prompt_id"], "prompt_tokens": r["prompt_tokens"],
                            "output_tokens": len(r["token_ids"]), "latency_s": r["end"] - r["start"],
                            "ttft_s": (r["first_token"] or r["end"]) - r["start"], "spec": r.get("spec")}) + "\n")
                dump(cell / "summary.json", {
                    "engine": args.engine, "drafter": drafter, "k": k, "bucket": bucket, "concurrency": c,
                    "num_requests": len(done), "output_tokens": sum(len(r["token_ids"]) for r in done),
                    "prompt_tokens_mean": sum(r["prompt_tokens"] for r in done) / len(done),
                    "wall_seconds": wall, "spec_totals": totals})
                print(f"CELL {args.engine} {bucket} c={c} {sum(len(r['token_ids']) for r in done) / wall:.1f} tok/s", flush=True)
            except Exception:
                dump(cell / "error.json", {"traceback": traceback.format_exc()})
                print(f"CELL_FAILED {args.engine} {bucket} c={c}", flush=True)
    llm.llm_engine.engine_core.shutdown()
    dump(out / "status.json", {"status": "complete", "ended_at_unix": time.time()})


if __name__ == "__main__":
    main()
