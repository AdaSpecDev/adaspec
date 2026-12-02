"""Replay the same SWE-bench arrivals for each fixed EAGLE-3 draft length."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import wraps
import json
import os
from pathlib import Path
import statistics
import time

from controller_pilot import (
    DATASET,
    DATASET_REVISION,
    EAGLE_DRAFT,
    EAGLE_REVISION,
    OUTPUT_LIMIT,
    PROMPT_LIMIT,
    TARGET,
    TARGET_REVISION,
    encode_cases,
    prepare,
)


MAX_DRAFT_K = 10
KS = tuple(range(MAX_DRAFT_K + 1))
# vLLM's draft-fit check counts both the tokens being verified and the next draft.
MAX_MODEL_LEN = PROMPT_LIMIT + OUTPUT_LIMIT + 2 * MAX_DRAFT_K + 1
MAX_BATCHED_TOKENS = 8192


@dataclass(frozen=True)
class Workload:
    arrival_rates: tuple[int, ...]
    prompts_per_rate: int
    max_batch_size: int
    batch_ranges: tuple[tuple[int, int], ...]
    repeat_prompts: bool = False

    @property
    def case_count(self) -> int:
        return self.prompts_per_rate * (1 if self.repeat_prompts else len(self.arrival_rates))


STANDARD = Workload((2, 8, 24, 96), 64, 32, ((1, 4), (5, 8), (9, 16), (17, 32)))
HIGH_CONCURRENCY = Workload((64, 192), 256, 100, ((50, 64), (65, 79), (80, 100)), True)
RECENT_ACCEPTANCE_THRESHOLD = 0.55


@contextmanager
def require_draft_headroom():
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    original = GPUModelRunner._input_fits_in_drafter

    @wraps(original)
    def checked(runner, metadata):
        fits = original(runner, metadata)
        if not fits:
            seq_len = None if metadata is None else metadata.max_seq_len
            raise RuntimeError(
                "vLLM skipped drafting during the serving replay "
                f"(sequence length={seq_len}, draft cap={runner.num_spec_tokens}, "
                f"drafter context limit={runner.effective_drafter_max_model_len})"
            )
        return fits

    GPUModelRunner._input_fits_in_drafter = checked
    try:
        yield
    finally:
        GPUModelRunner._input_fits_in_drafter = original


def replay(engine, prompts, params, rate, steps, *, request_acceptance=False, burst_size=1):
    arrival_times = [
        (index // burst_size * burst_size) / rate if rate is not None else 0.0
        for index in range(len(prompts))
    ]
    pending = iter(enumerate(prompts))
    next_prompt = next(pending, None)
    completed = {}
    internal_ids = {}
    steps.clear()
    started = time.perf_counter()
    arrival_base = time.time()
    while next_prompt is not None or engine.has_unfinished_requests():
        while next_prompt is not None:
            index, (case_id, token_ids) = next_prompt
            arrival = arrival_times[index]
            if time.perf_counter() - started < arrival:
                break
            internal_id = engine.add_request(
                case_id,
                {"prompt_token_ids": token_ids},
                params,
                arrival_time=arrival_base + arrival,
            )
            if request_acceptance:
                internal_ids[case_id] = internal_id
            next_prompt = next(pending, None)

        if engine.has_unfinished_requests():
            prior_steps = len(steps)
            step_started = time.perf_counter()
            outputs = engine.step()
            ended = time.perf_counter()
            if len(steps) > prior_steps:
                step = steps[-1]
                step["offset_s"] = step_started - started
                step["step_ms"] = (ended - step_started) * 1000
            for output in outputs:
                if output.finished:
                    completion = output.outputs[0]
                    result = dict(
                        finished_s=ended - started,
                        output_tokens=len(completion.token_ids),
                    )
                    if request_acceptance:
                        metrics = completion.spec_decode_metrics
                        if metrics is None:
                            raise RuntimeError("Per-request draft metrics were requested but missing")
                        result["verified_by_step"] = list(metrics.per_step_drafted)
                        result["accepted_by_step"] = list(metrics.per_step_accepted)
                    completed[output.request_id] = result
        elif next_prompt is not None:
            time.sleep(max(0, arrival_times[next_prompt[0]] - (time.perf_counter() - started)))

    requests = []
    for index, (case_id, token_ids) in enumerate(prompts):
        result = completed[case_id]
        count = result["output_tokens"]
        if count != params.max_tokens:
            raise RuntimeError(f"{case_id} produced {count} tokens, expected {params.max_tokens}")
        if request_acceptance:
            result["internal_request_id"] = internal_ids[case_id]
        arrival = arrival_times[index]
        requests.append(dict(
            case_id=case_id,
            prompt_tokens=len(token_ids),
            arrival_s=arrival,
            latency_ms=(result["finished_s"] - arrival) * 1000,
            **result,
        ))
    if sum(step["output_tokens"] for step in steps) != sum(r["output_tokens"] for r in requests):
        raise RuntimeError("Scheduler and request output token counts differ")
    return dict(
        request_rate=rate,
        elapsed_s=max(result["finished_s"] for result in completed.values()),
        requests=requests,
        steps=steps.copy(),
    )


def make_engine(k: int, max_batch_size: int, max_model_len: int, *, request_acceptance=False):
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from vllm import LLM
    from vllm.v1.core.sched.scheduler import Scheduler

    batch = None
    steps = []

    class FixedController:
        def forward(self, metadata):
            nonlocal batch
            batch = metadata
            return k

    class ServingScheduler(Scheduler):
        draft_length_controller_cls = FixedController

        def update_from_output(self, scheduler_output, model_runner_output):
            nonlocal batch
            outputs = super().update_from_output(scheduler_output, model_runner_output)
            if scheduler_output.num_scheduled_tokens:
                chosen_k = scheduler_output.num_spec_tokens_to_schedule
                if batch is None or batch.batch_size != len(scheduler_output.num_scheduled_tokens):
                    raise RuntimeError("Missing controller observation for the scheduled batch")
                if batch.max_k != MAX_DRAFT_K:
                    raise RuntimeError(f"Expected a draft cap of {MAX_DRAFT_K}, got {batch.max_k}")
                if chosen_k != k:
                    raise RuntimeError(f"Expected draft K={k}, scheduler chose K={chosen_k}")
                # The scheduler records the proposals verified in this step. The chosen
                # K controls the new proposals made for the following step.
                drafted, accepted = self.draft_acceptance_history.steps[-1]
                steps.append(dict(
                    batch_metadata=asdict(batch),
                    draft_k=chosen_k,
                    verified_by_position=drafted,
                    accepted_by_position=accepted,
                    output_tokens=sum(
                        len(response.new_token_ids)
                        for client in outputs.values()
                        for response in client.outputs
                    ),
                ))
                batch = None
            return outputs

    llm = LLM(
        model=TARGET,
        revision=TARGET_REVISION,
        tokenizer_revision=TARGET_REVISION,
        dtype="float16",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_model_len=max_model_len,
        max_num_seqs=max_batch_size,
        max_num_batched_tokens=MAX_BATCHED_TOKENS,
        gpu_memory_utilization=0.75,
        seed=42,
        scheduler_cls=ServingScheduler,
        per_request_spec_decode_metrics="detailed" if request_acceptance else "none",
        speculative_config=dict(
            method="eagle3",
            model=EAGLE_DRAFT,
            revision=EAGLE_REVISION,
            num_speculative_tokens=MAX_DRAFT_K,
            max_model_len=max_model_len,
        ),
    )
    return llm, steps


def collect(k: int, source: Path, output: Path, workload: Workload = STANDARD) -> None:
    llm, steps = make_engine(k, workload.max_batch_size, MAX_MODEL_LEN)
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    prompts = encode_cases(llm.get_tokenizer(), source)
    expected_count = workload.case_count
    if len(prompts) != expected_count or len({case_id for case_id, _ in prompts}) != expected_count:
        raise ValueError(f"The arrival trace requires {expected_count} distinct prompts")
    llm.generate(
        [{"prompt_token_ids": token_ids} for _, token_ids in prompts[:4]],
        SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        use_tqdm=False,
    )
    params = SamplingParams(
        temperature=0,
        max_tokens=OUTPUT_LIMIT,
        ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    phases = []
    with require_draft_headroom():
        for index, rate in enumerate(workload.arrival_rates):
            count = workload.prompts_per_rate
            start = 0 if workload.repeat_prompts else index * count
            print(f"K={k}, replaying {count} prompts at {rate} requests/s", flush=True)
            phase = replay(
                llm.llm_engine, prompts[start : start + count], params, rate, steps
            )
            phases.append(phase)
    save_run(output, k, workload.max_batch_size, MAX_MODEL_LEN, phases)


def save_run(output, k, max_batch_size, max_model_len, phases):
    import torch
    from vllm import __version__

    deepest_verified = max(
        (
            position
            for phase in phases
            for step in phase["steps"]
            for position, count in enumerate(step["verified_by_position"], 1)
            if count
        ),
        default=0,
    )
    if deepest_verified != k:
        raise RuntimeError(f"K={k} reached verification depth {deepest_verified}")

    result = dict(
        k=k,
        max_draft_k=MAX_DRAFT_K,
        max_model_len=max_model_len,
        target=TARGET,
        target_revision=TARGET_REVISION,
        draft=EAGLE_DRAFT,
        draft_revision=EAGLE_REVISION,
        dataset=DATASET,
        dataset_revision=DATASET_REVISION,
        gpu=torch.cuda.get_device_name(),
        vllm=__version__,
        max_batch_size=max_batch_size,
        max_batched_tokens=MAX_BATCHED_TOKENS,
        phases=phases,
    )
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    temporary.replace(output)


def diagnostic_groups(steps: list[dict]) -> dict[str, dict]:
    groups = {
        "decode_only": [],
        "with_prefill": [],
        "decode_recent_acceptance_below_55pct": [],
        "decode_recent_acceptance_at_least_55pct": [],
    }
    for step in steps:
        metadata = step["batch_metadata"]
        if not 50 <= len(metadata["context_lengths"]) <= 100:
            continue
        if metadata["scheduled_prefill_tokens"]:
            groups["with_prefill"].append(step)
            continue
        groups["decode_only"].append(step)
        # The first position is available at every positive K.
        proposed = metadata["drafted_by_position"][0]
        if proposed < 20:
            continue
        recent = metadata["accepted_by_position"][0] / proposed
        key = (
            "decode_recent_acceptance_below_55pct"
            if recent < RECENT_ACCEPTANCE_THRESHOLD
            else "decode_recent_acceptance_at_least_55pct"
        )
        groups[key].append(step)
    return {
        name: dict(
            steps=len(selected),
            mean_batch_size=round(statistics.mean(
                len(step["batch_metadata"]["context_lengths"]) for step in selected
            ), 2),
            output_tokens_per_second=round(
                1000 * sum(step["output_tokens"] for step in selected)
                / sum(step["step_ms"] for step in selected), 2
            ),
        )
        for name, selected in groups.items()
        if selected
    }


def summarize(directory: Path, workload: Workload = STANDARD) -> dict:
    runs = [json.loads((directory / f"k{k}.json").read_text()) for k in KS]
    settings = {key: value for key, value in runs[0].items() if key not in ("k", "phases")}
    if settings.get("max_draft_k") != MAX_DRAFT_K:
        raise ValueError(f"The serving summary requires a draft cap of {MAX_DRAFT_K}")
    if settings.get("max_model_len") != MAX_MODEL_LEN:
        raise ValueError(f"The serving summary requires a context limit of {MAX_MODEL_LEN}")
    if settings.get("max_batch_size") != workload.max_batch_size:
        raise ValueError("Serving runs used the wrong batch cap for this workload")
    loads = []
    bands = []
    diagnostics = {}
    for k, run in zip(KS, runs, strict=True):
        if run["k"] != k or {key: run[key] for key in settings} != settings:
            raise ValueError("Serving runs used different experimental settings")
        if tuple(phase["request_rate"] for phase in run["phases"]) != workload.arrival_rates:
            raise ValueError("Serving runs used the wrong request rates for this workload")
        batch_sizes = Counter()
        for reference, phase in zip(runs[0]["phases"], run["phases"], strict=True):
            fields = ("case_id", "prompt_tokens", "arrival_s")
            if (
                phase["request_rate"] != reference["request_rate"]
                or [tuple(row[field] for field in fields) for row in phase["requests"]]
                != [tuple(row[field] for field in fields) for row in reference["requests"]]
            ):
                raise ValueError("Serving runs used different prompt arrival traces")
            requests = phase["requests"]
            sizes = [len(step["batch_metadata"]["context_lengths"]) for step in phase["steps"]]
            batch_sizes.update(sizes)
            loads.append(dict(
                k=k,
                request_rate=phase["request_rate"],
                prompts=len(requests),
                max_observed_batch=max(sizes),
                steps_at_50_to_100=sum(50 <= size <= 100 for size in sizes),
                output_tokens_per_second=round(
                    sum(r["output_tokens"] for r in requests) / phase["elapsed_s"], 2
                ),
                p95_latency_ms=round(statistics.quantiles(
                    [r["latency_ms"] for r in requests], n=100, method="inclusive"
                )[94], 2),
            ))
        decode_steps = [
            step for phase in run["phases"] for step in phase["steps"]
            if not step["batch_metadata"]["scheduled_prefill_tokens"]
        ]
        for low, high in workload.batch_ranges:
            selected = [
                step for step in decode_steps
                if low <= len(step["batch_metadata"]["context_lengths"]) <= high
            ]
            if not selected:
                continue
            verified = [sum(counts) for counts in zip(
                *(step["verified_by_position"] for step in selected), strict=True
            )]
            accepted = [sum(counts) for counts in zip(
                *(step["accepted_by_position"] for step in selected), strict=True
            )]
            bands.append(dict(
                k=k,
                batch_sizes=[low, high],
                decode_steps=len(selected),
                total_steps=sum(batch_sizes[size] for size in range(low, high + 1)),
                output_tokens_per_second=round(
                    1000 * sum(step["output_tokens"] for step in selected)
                    / sum(step["step_ms"] for step in selected), 2
                ),
                verified_by_position=verified,
                accepted_by_position=accepted,
            ))
        if workload == HIGH_CONCURRENCY:
            for name, values in diagnostic_groups([
                step for phase in run["phases"] for step in phase["steps"]
            ]).items():
                diagnostics.setdefault(name, {})[k] = values
    summary = dict(settings, loads=loads, decode_batch_bands=bands)
    compact_loads = []
    for rate in workload.arrival_rates:
        rows = [row for row in loads if row["request_rate"] == rate]
        compact_loads.append(dict(
            request_rate=rate,
            output_tok_s_by_k=[row["output_tokens_per_second"] for row in rows],
            p95_ms_by_k=[row["p95_latency_ms"] for row in rows],
            max_batch_by_k=[row["max_observed_batch"] for row in rows],
        ))
    compact_bands = []
    for low, high in workload.batch_ranges:
        rows = {row["k"]: row for row in bands if row["batch_sizes"] == [low, high]}
        compact_bands.append(dict(
            batch_sizes=[low, high],
            output_tok_s_by_k=[rows.get(k, {}).get("output_tokens_per_second") for k in KS],
            decode_steps_by_k=[rows.get(k, {}).get("decode_steps", 0) for k in KS],
        ))
    compact = dict(ks=KS, loads=compact_loads, decode_batch_bands=compact_bands)
    if workload == HIGH_CONCURRENCY:
        for row in compact_loads:
            row["steps_at_50_to_100_by_k"] = [
                load["steps_at_50_to_100"] for load in loads
                if load["request_rate"] == row["request_rate"]
            ]
        compact["metadata_groups"] = {
            name: [rows.get(k) for k in KS] for name, rows in diagnostics.items()
        }
        summary["metadata_groups"] = diagnostics
    (directory / "summary.json").write_text(json.dumps(summary) + "\n")
    print(f"ADASPEC_SERVING {json.dumps(compact)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high-concurrency", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("cases", type=Path)
    collect_parser = commands.add_parser("collect")
    collect_parser.add_argument("k", type=int, choices=KS)
    collect_parser.add_argument("cases", type=Path)
    collect_parser.add_argument("output", type=Path)
    summary_parser = commands.add_parser("summarize")
    summary_parser.add_argument("directory", type=Path)
    commands.add_parser("actions")
    args = parser.parse_args()
    workload = HIGH_CONCURRENCY if args.high_concurrency else STANDARD
    if args.command == "prepare":
        prepare(args.cases, workload.case_count)
    elif args.command == "collect":
        collect(args.k, args.cases, args.output, workload)
    elif args.command == "summarize":
        summarize(args.directory, workload)
    else:
        print(*reversed(KS), sep="\n")


if __name__ == "__main__":
    main()
