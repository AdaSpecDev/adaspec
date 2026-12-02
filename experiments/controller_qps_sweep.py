"""Compare fixed draft lengths with paired steady and bursty arrival traces."""

import argparse
import json
from pathlib import Path
import random
import statistics

from controller_pilot import OUTPUT_LIMIT, encode_cases, prepare
from controller_serving import MAX_MODEL_LEN, make_engine, replay, require_draft_headroom, save_run


KS = tuple(range(1, 11))
REPEATED_KS = (1, 2, 3)
STEADY_RATES = tuple(range(64, 193, 8))
BURST_RATES = (64, 128, 192)
SCENARIOS = tuple(("steady", rate) for rate in STEADY_RATES) + tuple(
    ("bursty", rate) for rate in BURST_RATES
)
BURST_SIZE = 16
CASE_COUNT = 256
MAX_BATCH_SIZE = 100
REPEATS = 3


def collect(k: int, source: Path, output: Path) -> None:
    llm, steps = make_engine(k, MAX_BATCH_SIZE, MAX_MODEL_LEN)
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    prompts = encode_cases(llm.get_tokenizer(), source)
    if len(prompts) != CASE_COUNT or len({case_id for case_id, _ in prompts}) != CASE_COUNT:
        raise ValueError(f"The sweep requires {CASE_COUNT} distinct prompts")
    llm.generate(
        [{"prompt_token_ids": ids} for _, ids in prompts[:4]],
        SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        use_tqdm=False,
    )
    params = SamplingParams(
        temperature=0, max_tokens=OUTPUT_LIMIT, ignore_eos=True,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )
    phases = []
    with require_draft_headroom():
        for repeat in range(REPEATS if k in REPEATED_KS else 1):
            ordered = prompts.copy()
            if repeat:
                random.Random(42 + repeat).shuffle(ordered)
            scenarios = list(SCENARIOS)
            random.Random(42 + repeat).shuffle(scenarios)
            for traffic, rate in scenarios:
                burst_size = BURST_SIZE if traffic == "bursty" else 1
                print(f"K={k}, {traffic} at {rate} QPS, replay {repeat + 1}", flush=True)
                phase = replay(llm.llm_engine, ordered, params, rate, steps, burst_size=burst_size)
                phases.append(dict(phase, repeat=repeat, traffic=traffic, burst_size=burst_size))
    save_run(output, k, MAX_BATCH_SIZE, MAX_MODEL_LEN, phases)


def summarize(directory: Path) -> None:
    runs = [json.loads((directory / f"k{k}.json").read_text()) for k in KS]
    settings = {key: value for key, value in runs[0].items() if key not in ("k", "phases")}
    if (settings.get("max_batch_size"), settings.get("max_model_len")) != (
        MAX_BATCH_SIZE, MAX_MODEL_LEN
    ):
        raise ValueError("The run does not have the expected batch cap and context limit")

    traces = {}
    observations = {scenario: {} for scenario in SCENARIOS}
    for k, run in zip(KS, runs, strict=True):
        if run["k"] != k or {key: run[key] for key in settings} != settings:
            raise ValueError("Run settings differ across K")
        expected_repeats = REPEATS if k in REPEATED_KS else 1
        expected = {
            (traffic, rate, repeat)
            for traffic, rate in SCENARIOS for repeat in range(expected_repeats)
        }
        phases = {(p["traffic"], p["request_rate"], p["repeat"]): p for p in run["phases"]}
        if phases.keys() != expected or len(phases) != len(run["phases"]):
            raise ValueError(f"Missing or duplicate scenarios for K={k}")
        for (traffic, rate, repeat), phase in phases.items():
            requests = phase["requests"]
            burst_size = BURST_SIZE if traffic == "bursty" else 1
            if (
                len(requests) != CASE_COUNT or phase["burst_size"] != burst_size
                or any(row["arrival_s"] != (i // burst_size * burst_size) / rate
                       for i, row in enumerate(requests))
            ):
                raise ValueError(f"Incorrect arrival times for K={k}, {traffic}, QPS={rate}")
            cases = [(row["case_id"], row["prompt_tokens"]) for row in requests]
            if cases != traces.setdefault(repeat, cases):
                raise ValueError("Prompt sets or prompt order differ within a paired replay")
            sizes = [len(step["batch_metadata"]["context_lengths"]) for step in phase["steps"]]
            observations[traffic, rate].setdefault(k, {})[repeat] = dict(
                output_tok_s=sum(row["output_tokens"] for row in requests) / phase["elapsed_s"],
                p95_ms=statistics.quantiles(
                    [row["latency_ms"] for row in requests], n=100, method="inclusive"
                )[94],
                max_batch_size=max(sizes),
                steps_at_50_to_100=sum(50 <= size <= 100 for size in sizes),
            )

    rows = []
    compact = []
    for traffic, rate in SCENARIOS:
        by_k = observations[traffic, rate]
        first_pass = [by_k[k][0]["output_tok_s"] for k in KS]
        medians = {
            k: statistics.median(row["output_tok_s"] for row in by_k[k].values())
            for k in REPEATED_KS
        }
        best, second, *_ = sorted(REPEATED_KS, key=medians.__getitem__, reverse=True)
        paired = [
            100 * (by_k[best][repeat]["output_tok_s"] / by_k[second][repeat]["output_tok_s"] - 1)
            for repeat in range(REPEATS)
        ]
        compact_row = dict(
            traffic=traffic,
            qps=rate,
            first_pass_tok_s_by_k=[round(throughput, 2) for throughput in first_pass],
            first_pass_best_k=max(KS, key=lambda k: by_k[k][0]["output_tok_s"]),
            median_tok_s_for_k1_to_k3=[round(medians[k], 2) for k in REPEATED_KS],
            best_repeated_k=best,
            second_repeated_k=second,
            paired_gain_pct=[round(gain, 2) for gain in paired],
        )
        rows.append(dict(compact_row, results_by_k=by_k))
        compact.append(compact_row)
    summary = dict(settings, ks=KS, repeated_ks=REPEATED_KS, burst_size=BURST_SIZE, rows=rows)
    (directory / "summary.json").write_text(json.dumps(summary) + "\n")
    print(f"ADASPEC_QPS {json.dumps(compact)}", flush=True)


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
