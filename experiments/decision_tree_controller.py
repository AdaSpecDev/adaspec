"""Train and load a small draft-length decision tree on CPU."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.spec_decode.dynamic.controller import BatchMetadata


ACTIONS = (0, 1, 2, 3)


def features(
    lengths: tuple[int, ...],
    drafted: tuple[int, ...] = (),
    accepted: tuple[int, ...] = (),
    *,
    scheduled_prefill_tokens: int | None = None,
    verification_ms_per_token: float | None = None,
) -> dict[str, float]:
    """Encode controller inputs before the current K has been chosen."""
    if not lengths:
        raise ValueError("A decision needs at least one request")
    result = {
        "batch_size": len(lengths),
        "mean_context": sum(lengths) / len(lengths),
        "max_context": max(lengths),
        "context_range": max(lengths) - min(lengths),
    }
    if scheduled_prefill_tokens is not None:
        result["scheduled_prefill_tokens"] = scheduled_prefill_tokens
    if verification_ms_per_token is not None:
        result["verification_ms_per_token"] = verification_ms_per_token
    for i, (offered, survived) in enumerate(zip(drafted, accepted, strict=True), 1):
        if not 0 <= survived <= offered:
            raise ValueError(f"Invalid acceptance counts at position {i}")
        result[f"drafted_{i}"] = offered
        result[f"acceptance_{i}"] = survived / offered if offered else -1.0
    return result


@dataclass(frozen=True)
class TrainingBatch:
    observations: dict[str, float]
    throughput: tuple[float, ...]


def fit_verification_cost(runs: list[dict]) -> dict[str, list[tuple[float, float]]]:
    """Pair pure decode forwards at identical context lengths."""
    traces: dict[tuple[int, ...], dict[int, list[float]]] = {}
    for run in runs:
        for row in run["rows"]:
            probe = row.get("verification_probe")
            if probe is None:
                continue
            lengths = tuple(sorted(probe["context_lengths"]))
            count = probe["draft_tokens"]
            elapsed_ms = probe["target_ms"]
            if not lengths or count < 0 or not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                raise ValueError("Invalid verification probe")
            traces.setdefault(lengths, {}).setdefault(count, []).append(elapsed_ms)

    points: dict[str, list[tuple[float, float]]] = {}
    for lengths, levels in traces.items():
        timings = sorted((count, statistics.median(ms)) for count, ms in levels.items())
        slopes = [
            (hi_ms - lo_ms) / (hi_count - lo_count)
            for (lo_count, lo_ms), (hi_count, hi_ms) in zip(timings, timings[1:])
        ]
        if slopes:
            cost = max(0.0, statistics.median(slopes))
            points.setdefault(str(len(lengths)), []).append((statistics.mean(lengths), cost))
    return points


def estimate_verification_cost(
    lengths: tuple[int, ...], calibration: dict[str, list[tuple[float, float]]]
) -> float | None:
    if not calibration:
        return None
    points = calibration.get(str(len(lengths)))
    if not points:
        return -1.0
    mean = statistics.mean(lengths)
    return min(points, key=lambda point: abs(point[0] - mean))[1]


def train(
    batches: list[TrainingBatch],
    max_depth: int = 3,
    min_leaf: int = 2,
    *,
    verification_calibration: dict[str, list[tuple[float, float]]] | None = None,
) -> dict:
    """Split batches to minimize the throughput lost by a leaf's fixed action."""
    if not batches or max_depth < 0 or min_leaf < 1:
        raise ValueError("Training needs batches, nonnegative depth and a positive leaf size")
    names = sorted(set.intersection(*(set(batch.observations) for batch in batches)))
    regrets = []
    for batch in batches:
        if len(batch.throughput) != len(ACTIONS) or any(
            not math.isfinite(rate) or rate <= 0 for rate in batch.throughput
        ):
            raise ValueError("Every batch needs positive finite throughput for all four K values")
        best = max(batch.throughput)
        regrets.append(tuple(1 - rate / best for rate in batch.throughput))

    def best_action(indices: list[int]) -> tuple[int, float]:
        return min(
            ((k, sum(regrets[index][k] for index in indices)) for k in ACTIONS),
            key=lambda item: (item[1], item[0]),
        )

    def grow(indices: list[int], depth: int) -> dict:
        k, loss = best_action(indices)
        best_split = None
        if depth and len(indices) >= 2 * min_leaf:
            for feature in names:
                values = [batches[i].observations[feature] for i in indices]
                for threshold in sorted(set(values))[:-1]:
                    left = [i for i, value in zip(indices, values) if value <= threshold]
                    right = [i for i, value in zip(indices, values) if value > threshold]
                    if min(len(left), len(right)) < min_leaf:
                        continue
                    split_loss = best_action(left)[1] + best_action(right)[1]
                    if split_loss < loss - 1e-12:
                        loss = split_loss
                        best_split = feature, threshold, left, right
        if best_split is None:
            return {"k": k}
        feature, threshold, left, right = best_split
        return dict(
            feature=feature,
            threshold=threshold,
            left=grow(left, depth - 1),
            right=grow(right, depth - 1),
        )

    return dict(
        schema_version=1,
        max_k=ACTIONS[-1],
        training_batches=len(batches),
        verification_calibration=verification_calibration or {},
        tree=grow(list(range(len(batches))), max_depth),
    )


class DecisionTreeController:
    def __init__(self, model_path: Path) -> None:
        self.model = json.loads(model_path.read_text())
        if self.model["schema_version"] != 1:
            raise ValueError("Unsupported decision tree format")

    def forward(self, batch: "BatchMetadata") -> int:
        if batch.max_k != self.model["max_k"]:
            raise ValueError("The tree and scheduler must use the same maximum K")
        node = self.model["tree"]
        if "k" not in node:
            observed = features(
                batch.context_lengths,
                batch.drafted_by_position,
                batch.accepted_by_position,
                scheduled_prefill_tokens=getattr(batch, "scheduled_prefill_tokens", None),
                verification_ms_per_token=estimate_verification_cost(
                    batch.context_lengths, self.model.get("verification_calibration", {})
                ),
            )
            while "k" not in node:
                value = observed[node["feature"]]
                node = node["left"] if value <= node["threshold"] else node["right"]
        return node["k"]


def from_runs(directory: Path) -> tuple[list[TrainingBatch], dict]:
    """Join fixed-K replays on request IDs and the same starting observation."""
    runs = [json.loads((directory / f"k{k}.json").read_text()) for k in ACTIONS]
    if any(run["mode"] != f"k{k}" for k, run in zip(ACTIONS, runs, strict=True)):
        raise ValueError("A fixed-K file contains results for a different action")
    identity = ("target", "target_revision", "draft", "draft_revision", "gpu", "vllm")
    if any(any(run[key] != runs[0][key] for key in identity) for run in runs[1:]):
        raise ValueError("Fixed-K files use different models or runtime configurations")
    calibration = fit_verification_cost(runs)
    totals: dict[
        tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], int | None],
        list[tuple[int, float]],
    ] = {}
    for rows in zip(*(run["rows"] for run in runs), strict=True):
        initial = rows[0]
        for row in rows[1:]:
            for field in ("instances", "prompt_tokens", "batch_metadata"):
                if row.get(field) != initial.get(field):
                    raise ValueError(f"Fixed-K replays differ in {field} for {initial['instances']}")
        metadata = initial.get("batch_metadata", {})
        lengths = tuple(metadata.get("context_lengths", initial["prompt_tokens"]))
        drafted = tuple(metadata.get("drafted_by_position", ()))
        accepted = tuple(metadata.get("accepted_by_position", ()))
        prefill = metadata.get("scheduled_prefill_tokens")
        key = tuple(initial["instances"]), lengths, drafted, accepted, prefill
        buckets = totals.setdefault(key, [(0, 0.0) for _ in ACTIONS])
        for k, row in zip(ACTIONS, rows, strict=True):
            token_count = sum(len(tokens) for tokens in row["tokens"])
            seconds = row["seconds"]
            if not math.isfinite(seconds) or seconds <= 0 or token_count <= 0:
                raise ValueError("A replay needs positive token count and finite elapsed time")
            old_tokens, old_seconds = buckets[k]
            buckets[k] = (old_tokens + token_count, old_seconds + seconds)
    batches = [
        TrainingBatch(
            features(
                lengths,
                drafted,
                accepted,
                scheduled_prefill_tokens=prefill,
                verification_ms_per_token=estimate_verification_cost(lengths, calibration),
            ),
            tuple(tokens / seconds for tokens, seconds in buckets),
        )
        for (_, lengths, drafted, accepted, prefill), buckets in totals.items()
    ]
    return batches, calibration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Fixed-K run directory or one-batch summary")
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary-batch-size", type=int)
    args = parser.parse_args()
    calibration = None
    if args.source.is_dir():
        batches, calibration = from_runs(args.source)
    else:
        if args.summary_batch_size is None or args.summary_batch_size < 1:
            parser.error("a one-batch summary requires --summary-batch-size")
        summary = json.loads(args.source.read_text())
        if summary.get("distinct_batches", 1) != 1:
            parser.error("a summary may describe only one batch observation")
        rates = {row["mode"]: row["output_tokens_per_second"] for row in summary["rows"]}
        batches = [
            TrainingBatch(
                {"batch_size": args.summary_batch_size},
                tuple(rates[f"k{k}"] for k in ACTIONS),
            )
        ]
    model = train(batches, verification_calibration=calibration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + "\n")
    print(f"Trained on {len(batches)} distinct batch observations. Wrote {args.output}.")


if __name__ == "__main__":
    main()
