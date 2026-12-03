"""Summarize complete paired replays without hiding output differences."""

import argparse
import json
from pathlib import Path
import statistics


def summarize(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    runs = [
        json.loads(line) for line in (directory / "runs.jsonl").read_text().splitlines()
    ]
    keyed = {(r["scenario"], r["repeat"], str(r["mode"])): r for r in runs}
    scenarios = metadata.get("selected_scenarios", list(metadata["scenarios"]))
    expected = {
        (s, r, k)
        for s in scenarios
        for r in range(metadata["repeats"])
        for k in ("1", "2", "3", "dynamic", "oracle")
    }
    if keyed.keys() != expected or len(keyed) != len(runs):
        raise ValueError(
            f"Incomplete/duplicate suite: {len(runs)} rows, {len(expected)} expected"
        )
    rows = []
    for scenario in scenarios:
        groups = {
            k: [keyed[scenario, i, k] for i in range(metadata["repeats"])]
            for k in ("1", "2", "3", "dynamic", "oracle")
        }
        medians = {
            k: statistics.median(r["metrics"]["output_tok_s"] for r in group)
            for k, group in groups.items()
        }
        best = max(("1", "2", "3"), key=medians.__getitem__)
        paired = [
            100 * (a["metrics"]["output_tok_s"] / b["metrics"]["output_tok_s"] - 1)
            for a, b in zip(groups["dynamic"], groups[best])
        ]
        mismatches = []
        for a, b in zip(groups["dynamic"], groups[best]):
            refs = {r["request_id"]: r["token_ids"] for r in b["requests"]}
            mismatches.append(
                sum(r["token_ids"] != refs[r["request_id"]] for r in a["requests"])
            )
        rows.append(
            dict(
                scenario=scenario,
                median_tok_s=medians,
                best_static_k=int(best),
                paired_gain_pct=paired,
                paired_wins=sum(g > 0 for g in paired),
                mismatching_requests_by_repeat=mismatches,
                dynamic_transitions=[
                    r["metrics"]["transitions"] for r in groups["dynamic"]
                ],
                dynamic_p95_latency_ms=statistics.median(
                    r["metrics"]["latency_ms_p95"] for r in groups["dynamic"]
                ),
                best_static_p95_latency_ms=statistics.median(
                    r["metrics"]["latency_ms_p95"] for r in groups[best]
                ),
                oracle_gain_pct=[
                    100 * (a["metrics"]["output_tok_s"] /
                           b["metrics"]["output_tok_s"] - 1)
                    for a, b in zip(groups["dynamic"], groups["oracle"])
                ],
            )
        )
    (directory / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(
            row["scenario"],
            "best static",
            row["best_static_k"],
            "paired gain %",
            [round(g, 2) for g in row["paired_gain_pct"]],
            "output mismatches",
            row["mismatching_requests_by_repeat"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
