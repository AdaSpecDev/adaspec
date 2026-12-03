"""Measure what the fourth draft token costs and contributes at 192 QPS."""

import argparse
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path
import statistics

from controller_pilot import OUTPUT_LIMIT, encode_cases, prepare
from controller_qps_sweep import CASE_COUNT, MAX_BATCH_SIZE
from controller_serving import MAX_MODEL_LEN, make_engine, replay, require_draft_headroom, save_run


KS = (3, 4)
RATE = 192
STAGES = {
    "target_forward_ms": "_model_forward",
    "sampling_ms": "_sample",
    "draft_proposal_ms": "propose_draft_token_ids",
}


@contextmanager
def gpu_events():
    import torch
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    events = {stage: [] for stage in STAGES}
    methods = {}

    def timed(method, stage):
        @wraps(method)
        def wrapped(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = method(*args, **kwargs)
            end.record()
            events[stage].append((start, end))
            return result

        return wrapped

    try:
        for stage, name in STAGES.items():
            methods[name] = getattr(GPUModelRunner, name)
            setattr(GPUModelRunner, name, timed(methods[name], stage))
        yield events
    finally:
        for name, method in methods.items():
            setattr(GPUModelRunner, name, method)


def collect(k: int, source: Path, output: Path) -> None:
    llm, steps = make_engine(k, MAX_BATCH_SIZE, MAX_MODEL_LEN)
    import torch
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    prompts = encode_cases(llm.get_tokenizer(), source)
    if len(prompts) != CASE_COUNT:
        raise ValueError(f"Expected {CASE_COUNT} saved prompts")
    llm.generate(
        [{"prompt_token_ids": ids} for _, ids in prompts[:4]],
        SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        use_tqdm=False,
    )
    params = SamplingParams(
        temperature=0, max_tokens=OUTPUT_LIMIT, ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    print(f"K={k}, steady {RATE} QPS, measuring throughput and GPU stages", flush=True)
    with require_draft_headroom():
        phases = [
            replay(llm.llm_engine, prompts, params, RATE, steps)
            for _ in range(3)
        ]
        with gpu_events() as events:
            profile = replay(llm.llm_engine, prompts, params, RATE, steps)
        torch.cuda.synchronize()
    for stage, event_pairs in events.items():
        if len(event_pairs) != len(profile["steps"]):
            raise RuntimeError(f"{stage} did not record exactly one event pair per step")
        for step, (start, end) in zip(profile["steps"], event_pairs, strict=True):
            step[stage] = start.elapsed_time(end)
    profile["profiled"] = True
    save_run(output, k, MAX_BATCH_SIZE, MAX_MODEL_LEN, [*phases, profile])


def summarize(directory: Path) -> None:
    runs = [json.loads((directory / f"k{k}.json").read_text()) for k in KS]
    profiles = [next(phase for phase in run["phases"] if phase.get("profiled")) for run in runs]
    prompt_sets = [
        [(r["case_id"], r["prompt_tokens"], r["arrival_s"]) for r in profile["requests"]]
        for profile in profiles
    ]
    if prompt_sets[0] != prompt_sets[1]:
        raise ValueError("The two draft lengths used different prompts or arrivals")

    decode = []
    for profile in profiles:
        by_size = {}
        for step in profile["steps"]:
            metadata = step["batch_metadata"]
            if metadata["scheduled_prefill_tokens"] == 0:
                by_size.setdefault(len(metadata["context_lengths"]), []).append(step)
        decode.append(by_size)
    common_sizes = set(decode[0]) & set(decode[1])
    if not common_sizes:
        raise ValueError("The profiles have no common decode-only batch size")
    # Prefer the dominant shared size to avoid a comparison based on a rare step.
    size = max(common_sizes, key=lambda value: (min(len(groups[value]) for groups in decode), value))

    rows = []
    for k, run, groups in zip(KS, runs, decode, strict=True):
        steps = groups[size]
        rates = [
            sum(row["output_tokens"] for row in phase["requests"]) / phase["elapsed_s"]
            for phase in run["phases"] if not phase.get("profiled")
        ]
        row = dict(
            k=k,
            matching_steps=len(steps),
            throughput_tok_s=round(statistics.median(rates), 2),
            fourth_accepted=sum(step["accepted_by_position"][3] for step in steps),
            fourth_verified=sum(step["verified_by_position"][3] for step in steps),
            output_tokens_per_step=round(statistics.mean(s["output_tokens"] for s in steps), 2),
        )
        row.update({
            metric: round(statistics.mean(step[metric] for step in steps), 3)
            for metric in ("step_ms", *STAGES)
        })
        rows.append(row)
    summary = json.dumps(dict(qps=RATE, batch_size=size, rows=rows))
    (directory / "summary.json").write_text(summary + "\n")
    print(f"ADASPEC_QPS_DIAG {summary}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("actions")
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("cases", type=Path)
    collect_parser = commands.add_parser("collect")
    collect_parser.add_argument("k", type=int, choices=KS)
    collect_parser.add_argument("cases", type=Path)
    collect_parser.add_argument("output", type=Path)
    summary_parser = commands.add_parser("summarize")
    summary_parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "actions":
        print(*KS, sep="\n")
    elif args.command == "prepare":
        prepare(args.cases, CASE_COUNT)
    elif args.command == "collect":
        collect(args.k, args.cases, args.output)
    else:
        summarize(args.directory)


if __name__ == "__main__":
    main()
