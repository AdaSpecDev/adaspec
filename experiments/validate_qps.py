"""Paired correctness and serving validation for the QPS state machine."""

import argparse
import faulthandler
import hashlib
import json
import os
import random
import statistics
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from controller_pilot import (
    DATASET_REVISION,
    EAGLE_DRAFT,
    EAGLE_REVISION,
    OUTPUT_LIMIT,
    PROMPT_LIMIT,
    TARGET,
    TARGET_REVISION,
    encode_cases,
)
from controller_serving import require_draft_headroom
from qps_controller import QPSController


# Verification and the following draft both need spare context slots.
MAX_MODEL_LEN = PROMPT_LIMIT + OUTPUT_LIMIT + 2 * 3 + 1


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def make_engine():
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    from vllm import LLM
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.spec_decode.llm_base_proposer import SpecDecodeBaseProposer

    state = dict(
        mode=1,
        decisions=[],
        proposals=[],
        steps=[],
        scheduler=None,
        policy=QPSController(),
        decision_us=[],
        phase=0,
        offered_history=None,
    )

    class Policy:
        def forward(self, signals):
            t0 = time.perf_counter()
            mode = state["mode"]
            policy = state["policy"]
            if mode == "dynamic":
                if state["offered_history"] is not None:
                    signals = replace(
                        signals,
                        qps=state["offered_history"].qps,
                        arrival_cv=state["offered_history"].cv,
                    )
                previous_k = policy.k
                k = policy.forward(signals)
            elif mode == "cycle":
                k = (0, 1, 3, 2, 0)[len(state["decisions"]) % 5]
            else:
                k = mode
            state["decision_us"].append((time.perf_counter() - t0) * 1e6)
            decision = dict(
                **asdict(signals),
                k=k,
                traffic=policy.traffic,
                acceptance=signals.acceptance,
                phase=state["phase"],
                scheduler_qps=signals.qps,
            )
            if mode == "dynamic":
                decision.update(
                    changed=k != previous_k,
                    previous_k=previous_k,
                    cv=signals.arrival_cv,
                )
            state["decisions"].append(decision)
            return k

    class ValidationScheduler(Scheduler):
        draft_length_controller_cls = Policy

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            state["scheduler"] = self

        def update_from_output(self, output, runner_output):
            result = super().update_from_output(output, runner_output)
            if output.num_scheduled_tokens and self.draft_acceptance_history.steps:
                verified, accepted = self.draft_acceptance_history.steps[-1]
                state["steps"].append(
                    dict(
                        now=time.monotonic(),
                        k=output.num_spec_tokens_to_schedule,
                        drafted=sum(verified),
                        accepted=sum(accepted),
                        scheduled_requests=len(output.num_scheduled_tokens),
                    )
                )
            return result

    original = SpecDecodeBaseProposer.propose

    def checked(self, num_speculative_tokens, *args, **kwargs):
        result = original(self, num_speculative_tokens, *args, **kwargs)
        if result.shape[-1] != num_speculative_tokens:
            raise AssertionError(
                f"Proposer returned {result.shape}, expected k={num_speculative_tokens}"
            )
        state["proposals"].append(num_speculative_tokens)
        return result

    SpecDecodeBaseProposer.propose = checked
    llm = LLM(
        model=TARGET,
        revision=TARGET_REVISION,
        tokenizer_revision=TARGET_REVISION,
        dtype="float16",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=100,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.75,
        seed=42,
        scheduler_cls=ValidationScheduler,
        speculative_config=dict(
            method="eagle3",
            model=EAGLE_DRAFT,
            revision=EAGLE_REVISION,
            num_speculative_tokens=3,
            max_model_len=MAX_MODEL_LEN,
        ),
    )
    return llm, state


def reset(state, mode, policy=None):
    state["mode"] = mode
    state["policy"] = policy or QPSController()
    for key in ("decisions", "proposals", "steps", "decision_us"):
        state[key].clear()
    scheduler = state["scheduler"]
    scheduler.draft_acceptance_history.clear()
    scheduler.draft_arrival_history.arrivals.clear()
    scheduler.previous_draft_k = 3


def correctness(llm, state, prompts, output):
    from vllm import SamplingParams

    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True)
    records = []
    for batch in (1, 4):
        inputs = [{"prompt_token_ids": ids} for _, ids in prompts[:batch]]
        reference = None
        for mode in (0, 1, 2, 3, "cycle", 0):
            reset(state, mode)
            generated = llm.generate(inputs, params, use_tqdm=False)
            tokens = [list(r.outputs[0].token_ids) for r in generated]
            if reference is None:
                reference = tokens
            differences = [
                i for i, (a, b) in enumerate(zip(tokens, reference)) if a != b
            ]
            record = dict(
                batch=batch,
                mode=mode,
                output_tokens=tokens,
                mismatching_requests=differences,
                decisions=Counter(d["k"] for d in state["decisions"]),
                proposals=Counter(state["proposals"]),
            )
            records.append(record)
            output.write_text(json.dumps(records, indent=2))
            print("CORRECTNESS", batch, mode, "mismatches", differences, flush=True)
    return not any(r["mismatching_requests"] for r in records)


SCENARIOS = {
    "steady64": [(64, 1)],
    "steady128": [(128, 1)],
    "steady192": [(192, 1)],
    "bursty64": [(64, 16)],
    "bursty128": [(128, 16)],
    "bursty192": [(192, 16)],
    "rate_change": [(64, 1), (128, 1), (64, 1)],
    "traffic_change": [(192, 1), (192, 16)],
    "boundary": [(88, 1), (96, 1), (88, 1), (96, 1)],
}


def trace(prompts, phases):
    result = []
    base = 0
    for phase, (rate, burst) in enumerate(phases):
        for i, (case_id, tokens) in enumerate(prompts):
            result.append(
                (
                    f"{phase}:{case_id}",
                    tokens,
                    base + (i // burst * burst) / rate,
                    phase,
                )
            )
        base += len(prompts) / rate
    return result


def replay(llm, state, arrivals):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    params = SamplingParams(
        temperature=0,
        max_tokens=64,
        ignore_eos=True,
        output_kind=RequestOutputKind.DELTA,
    )
    engine = llm.llm_engine
    records = {
        name: dict(
            request_id=name,
            arrival_s=arrival,
            phase=phase,
            token_ids=[],
            deliveries=[],
            admitted_s=None,
        )
        for name, _, arrival, phase in arrivals
    }
    cursor = 0
    started_mono = time.monotonic()
    started = time.perf_counter()
    wall_started = time.time()
    state["phase"] = 0
    while cursor < len(arrivals) or engine.has_unfinished_requests():
        if cursor < len(arrivals):
            state["phase"] = arrivals[cursor][3]
        while cursor < len(arrivals):
            name, tokens, arrival, phase = arrivals[cursor]
            now = time.perf_counter() - started
            if now < arrival:
                break
            engine.add_request(
                name,
                {"prompt_token_ids": tokens},
                params,
                arrival_time=wall_started + arrival,
            )
            records[name]["admitted_s"] = now
            cursor += 1
        if engine.has_unfinished_requests():
            outputs = engine.step()
            ended = time.perf_counter() - started
            for out in outputs:
                r = records[out.request_id]
                tokens = list(out.outputs[0].token_ids)
                if tokens:
                    r["token_ids"].extend(tokens)
                    r["deliveries"].append([ended, len(tokens)])
                if out.finished:
                    r["finished_s"] = ended
        elif cursor < len(arrivals):
            time.sleep(max(0, arrivals[cursor][2] - (time.perf_counter() - started)))
    for r in records.values():
        if len(r["token_ids"]) != 64:
            raise AssertionError(f"Incorrect output length for {r['request_id']}")
        r["latency_ms"] = (r["finished_s"] - r["arrival_s"]) * 1000
        r["ttft_ms"] = (r["deliveries"][0][0] - r["arrival_s"]) * 1000
        r["tpot_ms"] = (r["finished_s"] - r["deliveries"][0][0]) * 1000 / 63
    elapsed = max(r["finished_s"] for r in records.values())
    ks = [d["k"] for d in state["decisions"]]
    time_by_k = Counter()
    for a, b in zip(state["decisions"], state["decisions"][1:]):
        time_by_k[a["k"]] += b["now"] - a["now"]
    metrics = dict(
        output_tok_s=len(records) * 64 / elapsed,
        elapsed_s=elapsed,
        transitions=sum(a != b for a, b in zip(ks, ks[1:])),
        decisions_by_k=dict(Counter(ks)),
        seconds_by_k=dict(time_by_k),
        traffic_decisions=dict(Counter(d["traffic"] for d in state["decisions"])),
        decision_us_median=statistics.median(state["decision_us"]),
        decision_us_p95=percentile(state["decision_us"], 0.95),
        drafted=sum(s["drafted"] for s in state["steps"]),
        accepted=sum(s["accepted"] for s in state["steps"]),
    )
    for metric in ("latency_ms", "ttft_ms", "tpot_ms"):
        values = [r[metric] for r in records.values()]
        metrics[metric + "_p50"] = percentile(values, 0.5)
        metrics[metric + "_p95"] = percentile(values, 0.95)
    return dict(
        started_monotonic=started_mono,
        metrics=metrics,
        requests=list(records.values()),
        decisions=state["decisions"].copy(),
        steps=state["steps"].copy(),
        proposal_counts=dict(Counter(state["proposals"])),
    )


def validate_dynamic_transitions(result, scenario):
    decisions = result["decisions"]
    for phase in {d["phase"] for d in decisions}:
        observed = [d for d in decisions if d["phase"] == phase]
        print(
            "PHASE_SIGNALS",
            scenario,
            phase,
            "qps",
            [round(min(d["qps"] for d in observed), 2),
             round(max(d["qps"] for d in observed), 2)],
            "k",
            sorted({d["k"] for d in observed}),
            "cv",
            sorted({round(d["arrival_cv"], 2) for d in observed
                    if d["arrival_cv"] is not None}),
            flush=True,
        )
    if scenario == "rate_change":
        phase_k = {
            phase: {d["k"] for d in decisions if d["phase"] == phase}
            for phase in range(3)
        }
        if phase_k != {0: {1}, 1: {3}, 2: {1}}:
            raise AssertionError(f"Expected QPS path 1 -> 3 -> 1, got {phase_k}")
    if scenario == "traffic_change":
        phase_k = {
            phase: {d["k"] for d in decisions if d["phase"] == phase}
            for phase in range(2)
        }
        if phase_k != {0: {3}, 1: {2}}:
            raise AssertionError(f"Expected traffic path 3 -> 2, got {phase_k}")


def main():
    faulthandler.dump_traceback_later(120, repeat=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=Path("cases.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--allow-output-differences", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-correctness", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS)
    parser.add_argument("--offered-signals", action="store_true")
    parser.add_argument("--calibration-table", type=Path)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--modes", nargs="+", default=[1, 2, 3, "dynamic"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.skip_correctness)
    llm, state = make_engine()
    prompts = encode_cases(llm.get_tokenizer(), args.cases)
    require_draft_headroom().__enter__()
    import torch

    import vllm

    (args.output / "metadata.json").write_text(
        json.dumps(
            dict(
                target_revision=TARGET_REVISION,
                draft_revision=EAGLE_REVISION,
                dataset_revision=DATASET_REVISION,
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                vllm=vllm.__version__,
                enforce_eager=True,
                max_k=3,
                max_model_len=MAX_MODEL_LEN,
                signal_source="generator_offered" if args.offered_signals
                              else "scheduler_ingress",
                repeats=args.repeats,
                scenarios=SCENARIOS,
                selected_scenarios=args.scenarios or list(SCENARIOS),
                arrival_trace="Same synchronized-wave generator as the published QPS sweep",
                cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )
    if args.skip_correctness:
        records = json.loads((args.output / "correctness.json").read_text())
        passed = not any(r["mismatching_requests"] for r in records)
    else:
        passed = correctness(llm, state, prompts, args.output / "correctness.json")
    if not passed and not args.allow_output_differences:
        raise RuntimeError("Greedy output differences; performance suite not started")
    if args.smoke_only:
        return
    from vllm import SamplingParams

    selected_scenarios = args.scenarios or list(SCENARIOS)
    for mode in (1, 2, 3):
        reset(state, mode)
        llm.generate(
            [{"prompt_token_ids": ids} for _, ids in prompts[:4]],
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
            use_tqdm=False,
        )
    completed = set()
    if args.resume:
        for line in (args.output / "runs.jsonl").read_text().splitlines():
            row = json.loads(line)
            completed.add((row["repeat"], row["scenario"], str(row["mode"])))
    with (args.output / "runs.jsonl").open("a" if args.resume else "x") as stream:
        for repeat in range(args.repeats):
            ordered = prompts.copy()
            random.Random(42 + repeat).shuffle(ordered)
            scenarios = selected_scenarios.copy()
            random.Random(100 + repeat).shuffle(scenarios)
            for scenario in scenarios:
                arrivals = trace(ordered, SCENARIOS[scenario])
                modes = args.modes.copy()
                random.Random(f"{repeat}:{scenario}").shuffle(modes)
                for mode in modes:
                    if (repeat, scenario, str(mode)) in completed:
                        continue
                    policy = QPSController(results_path=args.calibration_table)
                    oracle_rates = None
                    if args.oracle:
                        oracle_rates = {
                            phase: policy.tables["steady" if burst == 1 else "bursty"][rate]
                            for phase, (rate, burst) in enumerate(SCENARIOS[scenario])
                        }
                        policy = OracleController(oracle_rates)
                    reset(state, mode, policy)
                    if mode == "dynamic" and args.offered_signals:
                        state["offered_history"] = OfferedSignals(arrivals)
                    else:
                        state["offered_history"] = None
                    result = replay(llm, state, arrivals)
                    row = dict(repeat=repeat, scenario=scenario, mode=mode, **result)
                    if mode == "dynamic":
                        row["transitions_passed"] = validate_dynamic_transitions(
                            result, scenario
                        )
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    print(
                        "RUN",
                        repeat,
                        scenario,
                        mode,
                        json.dumps(result["metrics"]),
                        flush=True,
                    )
    (args.output / "COMPLETE").touch()


if __name__ == "__main__":
    main()
