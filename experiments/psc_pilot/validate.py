"""Check joined pilot records, complete timing, outputs, and paired equivalence."""

import argparse
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate_run(run):
    manifest = json.loads((run / "manifest.json").read_text())
    failures = []
    maps = [r for r in read(run / "request_map.jsonl") if r["type"] == "registered"]
    by_internal = {r["internal_request_id"]: r for r in maps}
    by_external = {r["request_id"]: r for r in maps}
    batches, timings, engine_steps, request_stats = [], [], [], []
    paths = list((run / "raw").glob("*.jsonl"))
    for path in paths:
        records = read(path)
        if not records or records[-1].get("type") != "summary":
            failures.append(f"Missing summary: {path.name}")
            continue
        summary = records[-1]
        if summary.get("dropped", 0) or summary.get("timings_incomplete", 0):
            failures.append(f"Loss/incomplete timing: {path.name}")
        if summary.get("written", 0) != sum(r["type"] == "batch" for r in records):
            failures.append(f"Batch summary mismatch: {path.name}")
        batches.extend(r for r in records if r["type"] == "batch")
        timings.extend(r for r in records if r["type"] == "timing")
        engine_steps.extend(r for r in records if r["type"] == "engine_step")
        request_stats.extend(r for r in records if r["type"] == "request")
    steps = {r["step"] for r in engine_steps}
    target_timings = {r["step"]: r for r in timings if r["phase"] == "target_forward"}
    full_decode_trials = set()
    for batch in batches:
        if batch["step"] not in steps or batch["step"] not in target_timings:
            failures.append(f"Unjoined batch/timing/engine step {batch['step']}")
        if batch["context_lengths_are_upper_bounds"] or batch["microbatched"]:
            failures.append("Unexpected approximate or microbatched state")
        if batch["num_tokens"] != sum(r["query_tokens"] for r in batch["requests"]):
            failures.append("Incorrect batch query token total")
        members = [by_internal.get(r["request_id"]) for r in batch["requests"]]
        if any(m is None for m in members):
            failures.append("Unknown internal request")
        elif len({m["trial_id"] for m in members}) != 1:
            failures.append("Cross-trial batch")
        elif len(members) == 4 and all(r["computed_tokens_cpu"] >= r["prompt_tokens"] for r in batch["requests"]):
            full_decode_trials.add(members[0]["trial_id"])
    for row in timings:
        if row.get("gpu_timing_status") != "complete" or row.get("gpu_elapsed_ms", 0) <= 0:
            failures.append(f"Invalid timing {row.get('step')}")
    if not batches or not target_timings or not engine_steps:
        failures.append("Missing batch, timing, or engine records")
    expected_trials = {r["trial_id"] for r in maps}
    if full_decode_trials != expected_trials:
        failures.append("Some trials lack full four-request decode overlap")
    if len(request_stats) != len(maps):
        failures.append("Missing completed request statistics")
    if manifest["strategy"] == "fixed_k3":
        if not any(r.get("speculative", {}).get("num_draft_tokens", 0) for r in engine_steps if r.get("speculative")):
            failures.append("Speculative run has no actual draft tokens")
        if not any(r["phase"].startswith("draft_proposal") for r in timings):
            failures.append("Speculative run has no draft timings")
    tokens = {key: [] for key in by_external}
    for row in read(run / "outputs.jsonl"):
        tokens[row["request_id"]].extend(row["token_ids"])
    if any(len(seq) != 64 for seq in tokens.values()):
        failures.append("Expected 64 generated tokens per request")
    equivalence = {}
    for request_id, token_ids in tokens.items():
        row = by_external[request_id]
        # The final component of trial_id is the repetition number.
        key = (row["batch_plan_id"], row["prompt_id"], row["trial_id"].rsplit("/", 1)[-1])
        equivalence[key] = token_ids
    report = {"passed": not failures, "failures": failures, "requests": len(maps), "batches": len(batches), "timings": len(timings), "full_decode_trials": len(full_decode_trials), "expected_trials": len(expected_trials)}
    (run / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return manifest["strategy"], equivalence, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    results = {}
    reports = {}
    for run in args.campaign.iterdir():
        if run.is_dir() and (run / "manifest.json").exists():
            strategy, outputs, report = validate_run(run)
            if strategy in results:
                raise RuntimeError("Validate each attempt-pair separately; duplicate strategy")
            results[strategy] = outputs
            reports[strategy] = report
    if set(results) != {"target_only", "fixed_k3"}:
        raise RuntimeError("Both strategies must be collected")
    baseline, spec = results["target_only"], results["fixed_k3"]
    mismatches = [list(k) for k in baseline if baseline[k] != spec.get(k)]
    report = {"passed": all(r["passed"] for r in reports.values()) and not mismatches and baseline.keys() == spec.keys(), "runs": reports, "greedy_equivalence_mismatches": mismatches}
    (args.campaign / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
