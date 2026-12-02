"""Smoke-test the AdaSpec controller and measure batch-level throughput."""

import argparse
from collections import Counter
from dataclasses import asdict
from functools import wraps
import json
import os
from pathlib import Path
import random
import statistics
import time


TARGET = "Qwen/Qwen3-8B"
TARGET_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DRAFT = "Qwen/Qwen3-0.6B"
DRAFT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EAGLE_DRAFT = "RedHatAI/Qwen3-8B-speculator.eagle3"
EAGLE_REVISION = "08610ffa01dd9f16731fe8f627b85905b6aa51c4"
DATASET = "princeton-nlp/SWE-bench"
DATASET_REVISION = "e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6"
MODES = ("target-only", "k0", "k1", "k2", "k3")
BATCH_SIZE = 4
TRAIN_BATCH_SIZES = (1, 2, BATCH_SIZE)
PROMPT_LIMIT = 2048
OUTPUT_LIMIT = 64
DIAGNOSTIC_STAGES = ("target", "draft", "sample")
BATCH_REPLAYS = 3
SMOKE_K_CYCLE = (0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3)


def prepare(output: Path, case_count: int = 7 * BATCH_SIZE) -> None:
    from huggingface_hub import hf_hub_download
    from pyarrow import parquet

    source = hf_hub_download(
        DATASET,
        filename="data/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    rows = parquet.read_table(
        source, columns=["instance_id", "repo", "problem_statement"]
    ).to_pylist()
    cases = random.Random(42).sample(rows, case_count)
    output.write_text(json.dumps(cases, indent=2) + "\n")
    print(f"Selected {len(cases)} cases from {DATASET} test", flush=True)


def encode_cases(tokenizer, source: Path) -> list[tuple[str, list[int]]]:
    return [
        (
            case["instance_id"],
            tokenizer.encode(
                f"Repository: {case['repo']}\n\n{case['problem_statement']}",
                add_special_tokens=False,
                truncation=True,
                max_length=PROMPT_LIMIT,
            ),
        )
        for case in json.loads(source.read_text())
    ]


def collect(
    mode: str,
    output: Path,
    cases_path: Path | None,
    *,
    diagnose: bool = False,
    baseline_path: Path | None = None,
    single_batch: bool = False,
    eagle3: bool = False,
    training: bool = False,
    tree_path: Path | None = None,
) -> None:
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.spec_decode.draft_model import DraftModelProposer
    from vllm.v1.spec_decode.dynamic.controller import BatchMetadata

    if eagle3:
        draft_method, draft_model, draft_revision = "eagle3", EAGLE_DRAFT, EAGLE_REVISION
    else:
        draft_method, draft_model, draft_revision = "draft_model", DRAFT, DRAFT_REVISION

    decisions: list[int] = []
    proposals: list[tuple[int, int]] = []
    history = None
    warmup = False
    observation = None
    probe_batch_size = 0
    probe_batch: BatchMetadata | None = None
    probe_shape: tuple[tuple[int, ...], int] | None = None
    probe_events = None
    tree = None
    if tree_path is not None:
        from decision_tree_controller import DecisionTreeController

        tree = DecisionTreeController(tree_path)

    class PilotController:
        def forward(self, batch: BatchMetadata) -> int:
            nonlocal observation, probe_batch
            if warmup:
                return batch.max_k
            if probe_batch_size:
                probe_batch = batch
            if training and observation is None:
                observation = asdict(batch)
            if tree is not None:
                k = tree.forward(batch)
            elif mode == "smoke":
                k = SMOKE_K_CYCLE[len(decisions) % len(SMOKE_K_CYCLE)]
            else:
                k = int(mode[1:])
            assert batch.context_lengths and k <= batch.max_k
            decisions.append(k)
            return k

    class PilotScheduler(Scheduler):
        draft_length_controller_cls = PilotController

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            nonlocal history
            if training:
                history = self.draft_acceptance_history

        def schedule(self, throttle_prefills: bool = False):
            nonlocal probe_shape
            output = super().schedule(throttle_prefills)
            if probe_batch_size and probe_events is None:
                probe_shape = None
                if (
                    probe_batch is not None
                    and len(output.num_scheduled_tokens) == probe_batch_size
                    and probe_batch.scheduled_prefill_tokens == 0
                ):
                    draft_tokens = sum(map(len, output.scheduled_spec_decode_tokens.values()))
                    if output.total_num_scheduled_tokens == probe_batch_size + draft_tokens:
                        probe_shape = probe_batch.context_lengths, draft_tokens
            return output

    engine_args = dict(
        revision=TARGET_REVISION,
        tokenizer_revision=TARGET_REVISION,
        dtype="float16",
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        max_model_len=PROMPT_LIMIT + OUTPUT_LIMIT + 16,
        max_num_seqs=BATCH_SIZE,
        max_num_batched_tokens=PROMPT_LIMIT * BATCH_SIZE,
        gpu_memory_utilization=0.75,
        seed=42,
    )
    if mode != "target-only":
        engine_args.update(
            scheduler_cls=PilotScheduler,
            speculative_config={
                "method": draft_method,
                "model": draft_model,
                "revision": draft_revision,
                "num_speculative_tokens": 3,
            },
        )
        if diagnose:
            engine_args["per_request_spec_decode_metrics"] = "detailed"
    model_label = TARGET if mode == "target-only" else f"{TARGET} with {draft_model}"
    print(f"Loading {model_label} ({mode})", flush=True)
    llm = LLM(model=TARGET, **engine_args)

    stage_events = {stage: [] for stage in DIAGNOSTIC_STAGES}
    if training:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        forward = GPUModelRunner._model_forward

        @wraps(forward)
        def probe_forward(*args, **kwargs):
            nonlocal probe_events
            if probe_shape is None or probe_events is not None:
                return forward(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = forward(*args, **kwargs)
            end.record()
            probe_events = probe_shape, start, end
            return result

        GPUModelRunner._model_forward = probe_forward

    if diagnose:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner

        def instrument(owner, method, stage):
            original = getattr(owner, method)

            @wraps(original)
            def timed(*args, **kwargs):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                result = original(*args, **kwargs)
                end.record()
                stage_events[stage].append((start, end))
                return result

            setattr(owner, method, timed)

        instrument(GPUModelRunner, "_model_forward", "target")
        instrument(GPUModelRunner, "_sample", "sample")
        if eagle3:
            from vllm.v1.spec_decode.eagle import EagleProposer

            instrument(EagleProposer, "propose", "draft")
        else:
            instrument(DraftModelProposer, "propose", "draft")

    # Install the smoke probe after initialization, excluding warmup and profiling.
    if mode == "smoke":
        propose = DraftModelProposer.propose

        def traced_propose(self, num_speculative_tokens, *args, **kwargs):
            draft_ids = propose(self, num_speculative_tokens, *args, **kwargs)
            proposals.append((num_speculative_tokens, draft_ids.shape[-1]))
            return draft_ids

        DraftModelProposer.propose = traced_propose

    output_limit = 32 if mode == "smoke" and baseline_path is None else OUTPUT_LIMIT
    params = SamplingParams(temperature=0, max_tokens=output_limit, ignore_eos=True)
    if training:
        probe_params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    tokenizer = llm.get_tokenizer()
    if mode == "smoke" and baseline_path is None:
        token = tokenizer.encode(" hello", add_special_tokens=False)[0]
        inputs = [("generated", [token] * 128)]
    else:
        assert cases_path is not None
        inputs = encode_cases(tokenizer, cases_path)
        if diagnose or single_batch:
            first_measured_batch = inputs[BATCH_SIZE : 2 * BATCH_SIZE]
            if len(first_measured_batch) != BATCH_SIZE:
                raise RuntimeError("The saved cases do not contain a full timed batch")
            inputs = first_measured_batch * (1 + BATCH_REPLAYS)

    expected = None
    if baseline_path is not None:
        baseline = json.loads(baseline_path.read_text())
        if (baseline["mode"], baseline["target"], baseline["target_revision"]) != (
            "target-only", TARGET, TARGET_REVISION
        ) or baseline["vllm"] != vllm.__version__:
            raise RuntimeError("The saved baseline must use the same target and vLLM revision")
        expected = baseline["rows"][0]
        by_id = dict(inputs)
        inputs = [(case_id, by_id[case_id]) for case_id in expected["instances"]]
        if [len(ids) for _, ids in inputs] != expected["prompt_tokens"]:
            raise RuntimeError("Prompt lengths differ from the saved baseline")

    if mode == "smoke":
        prompts = [{"prompt_token_ids": ids} for _, ids in inputs]
        responses = llm.generate(prompts, params, use_tqdm=False)
        tokens = [list(response.outputs[0].token_ids) for response in responses]
        if len(tokens) != len(inputs) or any(len(seq) != output_limit for seq in tokens):
            raise RuntimeError("The controller check did not finish generating the batch")
        verify_transitions(decisions, proposals)
        if expected is not None and tokens != expected["tokens"]:
            raise RuntimeError("Controller output differs from the saved target-only tokens")
        output.write_text(json.dumps(dict(
            target=TARGET,
            draft=DRAFT,
            instances=[case_id for case_id, _ in inputs],
            target_only_match=expected is not None,
            decisions=decisions,
            proposals=proposals,
        ), indent=2) + "\n")
        print("ADASPEC_CHECK PASS: all 12 K transitions reached the drafter", flush=True)
        return

    rows = []
    for index in range(0, len(inputs), BATCH_SIZE):
        if training:
            if index == 0:
                continue
            if history is None:
                raise RuntimeError("Training collection requires scheduler acceptance history")
            # Use the same full-depth replay to expose every acceptance position.
            history.clear()
            warmup = True
            reference = [
                {"prompt_token_ids": ids}
                for _, ids in inputs[index - BATCH_SIZE : index]
            ]
            llm.generate(reference, params, use_tqdm=False)
            warmup = False
            observation = None
        for events in stage_events.values():
            events.clear()
        batch = inputs[index : index + BATCH_SIZE]
        if training:
            size_index = (index // BATCH_SIZE - 1) % len(TRAIN_BATCH_SIZES)
            batch = batch[: TRAIN_BATCH_SIZES[size_index]]
        prompts = [{"prompt_token_ids": token_ids} for _, token_ids in batch]
        torch.cuda.synchronize()
        started = time.perf_counter()
        responses = llm.generate(prompts, params, use_tqdm=False)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        tokens = [list(response.outputs[0].token_ids) for response in responses]
        if len(tokens) != len(prompts) or any(len(seq) != output_limit for seq in tokens):
            raise RuntimeError(f"Incomplete output for {mode}, batch {index // BATCH_SIZE}")
        if index > 0:
            row = dict(
                instances=[case_id for case_id, _ in batch],
                prompt_tokens=[len(token_ids) for _, token_ids in batch],
                seconds=seconds,
                tokens=tokens,
            )
            if training:
                if observation is None:
                    raise RuntimeError("No pre-decision batch observation was captured")
                row["batch_metadata"] = observation
                # Time only the first full decode forward in a short separate replay.
                probe_batch_size = len(batch)
                probe_batch = probe_shape = probe_events = None
                llm.generate(prompts, probe_params, use_tqdm=False)
                probe_batch_size = 0
                probe_shape = None
                torch.cuda.synchronize()
                if probe_events is not None:
                    (lengths, draft_tokens), start, end = probe_events
                    row["verification_probe"] = dict(
                        context_lengths=lengths,
                        draft_tokens=draft_tokens,
                        target_ms=start.elapsed_time(end),
                    )
            if diagnose:
                for stage, events in stage_events.items():
                    row[f"{stage}_calls"] = len(events)
                    row[f"{stage}_ms"] = sum(
                        start.elapsed_time(end) for start, end in events
                    )
                drafted, accepted = [], []
                for response in responses:
                    metrics = response.outputs[0].spec_decode_metrics
                    if metrics is not None:
                        drafted.extend(metrics.per_step_drafted)
                        accepted.extend(metrics.per_step_accepted)
                row["drafted"] = drafted
                row["accepted"] = accepted
            rows.append(row)

    if diagnose:
        for row in rows:
            if not row["target_calls"] or not row["sample_calls"]:
                raise RuntimeError("Target or sampling instrumentation recorded no calls")
            if mode != "target-only" and not row["draft_calls"]:
                raise RuntimeError("Draft instrumentation recorded no calls")
            if mode in ("k1", "k2", "k3") and not sum(row["drafted"]):
                raise RuntimeError("No proposed tokens were observed in acceptance metrics")
            if len(row["drafted"]) != len(row["accepted"]):
                raise RuntimeError("Proposed and accepted counts do not align")

    result = dict(
        mode=mode,
        target=TARGET,
        target_revision=TARGET_REVISION,
        draft=draft_model if mode != "target-only" else None,
        draft_method=draft_method if mode != "target-only" else None,
        draft_revision=draft_revision if mode != "target-only" else None,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        vllm=vllm.__version__,
        rows=rows,
        scheduler_k_counts=Counter(decisions),
        probe=proposals,
    )
    output.write_text(json.dumps(result, indent=2) + "\n")
    if mode in MODES[1:] and set(decisions) != {int(mode[1:])}:
        raise RuntimeError(f"Unexpected scheduler decisions for {mode}: {set(decisions)}")
    if diagnose:
        summary = diagnostic_summary(mode, rows)
        summary.update(target=result["target"], draft=result["draft"], vllm=result["vllm"])
        print("ADASPEC_DIAG " + json.dumps(summary), flush=True)


def verify_transitions(decisions: list[int], proposals: list[tuple[int, int]]) -> None:
    observed = [k for k, _ in proposals]
    if observed != decisions[: len(proposals)]:
        raise RuntimeError("The draft model received a different sequence of K values")
    if any(k != width for k, width in proposals):
        raise RuntimeError("The draft model returned the wrong proposal width")
    wanted = {(left, right) for left in range(4) for right in range(4) if left != right}
    missing = wanted - set(zip(observed, observed[1:]))
    if missing:
        raise RuntimeError(f"Missing K transitions: {sorted(missing)}")


def diagnostic_summary(mode: str, rows: list[dict]) -> dict:
    drafted = [n for row in rows for n in row["drafted"]]
    accepted = [n for row in rows for n in row["accepted"]]
    summary = dict(
        mode=mode,
        instances=rows[0]["instances"],
        replays=len(rows),
        wall_ms=round(1000 * statistics.median(row["seconds"] for row in rows), 2),
        proposed=sum(drafted),
        accepted=sum(accepted),
        proposed_by_position=[
            sum(n >= position for n in drafted) for position in (1, 2, 3)
        ],
        accepted_by_position=[
            sum(n >= position for n in accepted) for position in (1, 2, 3)
        ],
    )
    for stage in DIAGNOSTIC_STAGES:
        stage_ms = statistics.median(row[f"{stage}_ms"] for row in rows)
        summary[f"{stage}_ms"] = round(stage_ms, 2)
        summary[f"{stage}_calls"] = statistics.median(
            row[f"{stage}_calls"] for row in rows
        )
    return summary


def summarize(directory: Path) -> None:
    results = [json.loads((directory / f"{mode}.json").read_text()) for mode in MODES]
    baseline_trials = results[0]["rows"]
    baseline_tokens = sum(len(seq) for row in baseline_trials for seq in row["tokens"])
    baseline_rate = baseline_tokens / sum(row["seconds"] for row in baseline_trials)
    rows = []
    for result in results:
        trials = result["rows"]
        tokens = sum(len(seq) for row in trials for seq in row["tokens"])
        seconds = sum(row["seconds"] for row in trials)
        median_seconds = statistics.median(row["seconds"] for row in trials)
        mismatches = 0
        for row, baseline in zip(trials, baseline_trials, strict=True):
            if row["instances"] != baseline["instances"]:
                raise RuntimeError("Compared runs used different request batches")
            mismatches += row["tokens"] != baseline["tokens"]
        rows.append(
            dict(
                mode=result["mode"],
                trials=len(trials),
                output_tokens_per_second=round(tokens / seconds, 2),
                speedup_vs_target_only=round((tokens / seconds) / baseline_rate, 3),
                median_batch_ms=round(1000 * median_seconds, 2),
                batches_with_greedy_mismatches=mismatches,
            )
        )
    summary = dict(
        dataset=DATASET,
        revision=DATASET_REVISION,
        split="test",
        target=results[0]["target"],
        draft=results[1]["draft"],
        draft_method=results[1].get("draft_method", "draft_model"),
        draft_revision=results[1]["draft_revision"],
        gpu=results[0]["gpu"],
        vllm=results[0]["vllm"],
        rows=rows,
    )
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("ADASPEC_SUMMARY " + json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=(*MODES, "smoke", "prepare", "summarize", "tree"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--single-batch", action="store_true")
    parser.add_argument("--eagle3", action="store_true")
    parser.add_argument("--training", action="store_true")
    parser.add_argument("--tree", type=Path)
    args = parser.parse_args()
    if args.diagnose and args.mode not in MODES:
        parser.error("--diagnose requires a fixed benchmark mode")
    if args.single_batch and args.mode not in (*MODES, "tree"):
        parser.error("--single-batch requires a fixed benchmark mode")
    if args.eagle3 and args.mode not in (*MODES, "tree"):
        parser.error("--eagle3 requires a fixed benchmark mode")
    if args.mode in (*MODES, "tree") and args.cases is None:
        parser.error("collecting benchmark data requires --cases")
    if args.baseline is not None and (args.mode != "smoke" or args.cases is None):
        parser.error("--baseline requires smoke mode and --cases")
    if args.training and (
        args.mode not in MODES[1:] or not args.eagle3 or args.single_batch or args.diagnose
    ):
        parser.error("--training requires an EAGLE-3 fixed-K sweep over the saved cases")
    if args.mode == "tree" and (args.tree is None or not args.eagle3):
        parser.error("tree mode requires --tree and --eagle3")
    if args.tree is not None and args.mode != "tree":
        parser.error("--tree requires tree mode")
    if args.mode == "summarize":
        summarize(args.path)
    elif args.mode == "prepare":
        prepare(args.path)
    else:
        collect(
            args.mode, args.path, args.cases,
            diagnose=args.diagnose, baseline_path=args.baseline,
            single_batch=args.single_batch, eagle3=args.eagle3,
            training=args.training, tree_path=args.tree,
        )


if __name__ == "__main__":
    main()
