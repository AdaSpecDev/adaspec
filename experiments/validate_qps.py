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


class OfferedSignals:
    """One-second trailing QPS and CV from the offered arrival trace."""

    def __init__(self, arrivals, window_seconds=1.0):
        self.times = sorted(arrival for _, _, arrival, _ in arrivals)
        self.window_seconds = window_seconds
        self.cursor = 0
        self.left = 0
        self.qps = 0.0
        self.cv = None

    def update(self, now):
        while self.cursor < len(self.times) and self.times[self.cursor] <= now:
            self.cursor += 1
        cutoff = now - self.window_seconds
        while self.left < self.cursor and self.times[self.left] <= cutoff:
            self.left += 1
        window = self.times[self.left:self.cursor]
        gaps = [b - a for a, b in zip(window, window[1:])]
        self.qps = len(window) / self.window_seconds
        if len(gaps) >= 2 and statistics.mean(gaps) > 0:
            self.cv = statistics.pstdev(gaps) / statistics.mean(gaps)
        else:
            self.cv = None


class OracleController:
    """Phase-aware reference that uses the measured fixed-K winners."""

    def __init__(self, winners):
        self.winners = winners
        self.k = 1
        self.traffic = "oracle"
        self.phase = 0
        self.last_selection = {}

    def set_phase(self, phase):
        self.phase = phase

    def forward(self, signals):
        previous = self.k
        self.k = self.winners[self.phase]
        self.last_selection = dict(
            changed=previous != self.k,
            previous_k=previous,
            k=self.k,
            qps=signals.qps,
            cv=signals.arrival_cv,
            traffic=self.traffic,
        )
        return self.k


class DynamicController:
    def __init__(self, controller):
        self.controller = controller
        self.traffic = controller.traffic
        self.last_selection = {}

    def forward(self, signals):
        k = self.controller.forward(signals)
        self.traffic = self.controller.traffic
        self.last_selection = self.controller.last_selection
        return k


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
        policy=None,
        decision_us=[],
        phase=0,
        offered_history=None,
    )

    class Policy:
        def forward(self, signals):
            t0 = time.perf_counter()
            mode = state["mode"]
            if mode in ("dynamic", "oracle"):
                scheduler_signals = signals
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
            state["decisions"].append(
                dict(
                    **asdict(signals),
                    k=k,
                    traffic=(state["policy"].traffic
                             if state["policy"] is not None else "fixed"),
                    acceptance=signals.acceptance,
                    phase=state["phase"],
                    **(state["policy"].last_selection
                       if mode in ("dynamic", "oracle") else {}),
                    scheduler_qps=asdict(
                        scheduler_signals if mode in ("dynamic", "oracle")
                        else signals
                    )["qps"],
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
    if policy is None and mode in ("dynamic", "oracle"):
        policy = DynamicController(QPSController())
    state["policy"] = policy
    for key in ("decisions", "proposals", "steps", "decision_us"):
        state[key].clear()
    scheduler = state["scheduler"]
    scheduler.draft_acceptance_history.clear()
    scheduler.draft_arrival_history.arrivals.clear()
    scheduler.previous_draft_k = 3
    state["offered_history"] = None
    state["phase"] = 0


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
        now = time.perf_counter() - started
        if state["offered_history"] is not None:
            state["offered_history"].update(now)
        if cursor < len(arrivals):
            state["phase"] = arrivals[cursor][3]
            if hasattr(state["policy"], "set_phase"):
                state["policy"].set_phase(state["phase"])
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


def validate_dynamic_transitions(result, scenario, calibration_path=None):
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
    if scenario in ("rate_change", "traffic_change") and calibration_path:
        expected = expected_phase_winners(scenario, calibration_path)
        phase_k = {
            phase: {d["k"] for d in decisions if d["phase"] == phase}
            for phase in expected
        }
        expected_k = {phase: {k} for phase, k in expected.items()}
        if phase_k != expected_k:
            print("TRANSITION_MISMATCH", scenario, "expected", expected_k,
                  "observed", phase_k, flush=True)
            return False
    return True


def calibration_winners(path):
    tables = qps_controller.load_results(path)
    return {
        (traffic, rate): max(range(1, 4), key=lambda k: rates[k - 1])
        for traffic, rows in tables.items()
        for rate, rates in rows.items()
    }


def expected_phase_winners(scenario, calibration_path):
    winners = calibration_winners(calibration_path)
    return {
        phase: winners[("steady" if burst == 1 else "bursty", rate)]
        for phase, (rate, burst) in enumerate(SCENARIOS[scenario])
    }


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
    parser.add_argument("--modes", nargs="+", default=[1, 2, 3, "dynamic"])
    parser.add_argument("--correctness-reference", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.skip_correctness)
    args.modes = [int(mode) if str(mode).isdigit() else mode for mode in args.modes]
    if any(mode not in (1, 2, 3, "dynamic", "oracle") for mode in args.modes):
        parser.error("Modes must be 1, 2, 3, dynamic, or oracle")
    if "oracle" in args.modes and not args.calibration_table:
        parser.error("Oracle mode requires --calibration-table")
    if args.smoke_only:
        args.output.mkdir(parents=True, exist_ok=True)
    elif args.resume:
        if not (args.output / "metadata.json").is_file():
            parser.error("--resume requires an existing metadata.json")
    elif (args.output / "runs.jsonl").exists():
        parser.error("Output already has runs.jsonl; choose a new directory or --resume")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
    if args.skip_correctness and not args.correctness_reference:
        args.correctness_reference = args.output / "correctness.json"
    if args.skip_correctness and not args.correctness_reference.is_file():
        parser.error("--skip-correctness requires --correctness-reference")
    import controller_hook032  # noqa: F401

    llm, state = make_engine()
    prompts = encode_cases(llm.get_tokenizer(), args.cases)
    draft_guard = require_draft_headroom()
    draft_guard.__enter__()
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
                prompt_count=len(prompts),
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
        records = json.loads(args.correctness_reference.read_text())
        passed = not any(r["mismatching_requests"] for r in records)
    else:
        passed = correctness(llm, state, prompts, args.output / "correctness.json")
    if not passed and not args.allow_output_differences:
        raise RuntimeError("Greedy output differences; performance suite not started")
    if args.smoke_only:
        draft_guard.__exit__(None, None, None)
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
                    if mode == "oracle":
                        policy = OracleController(
                            expected_phase_winners(scenario, args.calibration_table)
                        )
                    elif mode == "dynamic":
                        policy = DynamicController(
                            QPSController(results_path=args.calibration_table)
                        )
                    else:
                        policy = None
                    reset(state, mode, policy)
                    if mode in ("dynamic", "oracle") and args.offered_signals:
                        state["offered_history"] = OfferedSignals(arrivals)
                    result = replay(llm, state, arrivals)
                    row = dict(repeat=repeat, scenario=scenario, mode=mode, **result)
                    if mode in ("dynamic", "oracle"):
                        row["transitions_passed"] = validate_dynamic_transitions(
                            result, scenario, args.calibration_table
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
    (args.output / "COMPLETE").write_text("complete\n")
    draft_guard.__exit__(None, None, None)


if __name__ == "__main__":
    main()
