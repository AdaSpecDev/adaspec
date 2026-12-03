"""Turn paired fixed-K A100 replays into the controller calibration table."""

import argparse
import json
from pathlib import Path
import statistics


SCENARIOS = [f"{traffic}{rate}" for traffic in ("steady", "bursty")
             for rate in (64, 128, 192)]


def write_table(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    runs = [json.loads(line) for line in
            (directory / "runs.jsonl").read_text().splitlines()]
    expected = {(s, r, str(k)) for s in SCENARIOS
                for r in range(metadata["repeats"]) for k in (1, 2, 3)}
    observed = {(r["scenario"], r["repeat"], str(r["mode"])) for r in runs}
    if observed != expected or len(observed) != len(runs):
        raise ValueError(f"Incomplete calibration: {len(observed)} of {len(expected)} rows")
    lines = [
        "# A100 EAGLE-3 QPS calibration", "",
        f"GPU: {metadata['gpu']}; {metadata['repeats']} paired repeats; "
        f"{metadata['prompt_count']} prompts per phase; 64 output tokens.",
        "Median output tokens/second; final column counts paired wins over the runner-up.",
        "",
    ]
    compact = []
    for traffic, heading in (("steady", "Steady traffic"),
                             ("bursty", "Bursts")):
        lines.extend([f"## {heading}", "",
                      "| Offered QPS | K=1 | K=2 | K=3 | Beat runner-up |",
                      "|---:|---:|---:|---:|---:|"])
        for rate in (64, 128, 192):
            scenario = f"{traffic}{rate}"
            selected = {k: sorted(
                (r for r in runs if r["scenario"] == scenario and r["mode"] == k),
                key=lambda r: r["repeat"]) for k in (1, 2, 3)}
            medians = {k: statistics.median(
                r["metrics"]["output_tok_s"] for r in selected[k]) for k in (1, 2, 3)}
            best, second, _ = sorted((1, 2, 3), key=medians.get, reverse=True)
            gains = [100 * (a["metrics"]["output_tok_s"] /
                            b["metrics"]["output_tok_s"] - 1)
                     for a, b in zip(selected[best], selected[second])]
            cells = [f"**{medians[k]:.2f}**" if k == best else f"{medians[k]:.2f}"
                     for k in (1, 2, 3)]
            lines.append(f"| {rate} | " + " | ".join(cells) +
                         f" | {sum(g > 0 for g in gains)}/{len(gains)} |")
            compact.append(dict(scenario=scenario, medians=medians,
                                best_k=best, paired_gain_pct=gains))
        lines.append("")
    (directory / "a100_qps_grid_results.md").write_text("\n".join(lines))
    (directory / "calibration_summary.json").write_text(
        json.dumps(compact, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    write_table(parser.parse_args().directory)
