"""Aggregate a campaign into runs.csv / requests.csv and a sanity-check report."""

import argparse
import csv
import json
from pathlib import Path
import statistics

MAX_POS = 16


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def mean(values):
    return statistics.fmean(values) if values else None


def ratio(a, b):
    return a / b if a is not None and b else None


def load(campaign):
    runs, requests = [], {}
    for status_path in sorted(campaign.glob("*/c*/status.json")):
        run = status_path.parent
        manifest, status = read_json(run / "manifest.json"), read_json(status_path)
        row = {"config_id": manifest["config_id"], "method": manifest["method"],
               "drafter": manifest.get("drafter") or "", "k": manifest["k"],
               "spec_params": json.dumps(manifest.get("spec") or {}, sort_keys=True),
               "concurrency": manifest["concurrency"], "status": status["status"],
               "error": "", "gpu": manifest.get("gpu", ""), "vllm_version": manifest.get("vllm_version", ""),
               "async_scheduling": manifest.get("async_scheduling"),
               "model_start_s": manifest.get("model_start_seconds")}
        if status["status"] == "failed":
            lines = [l for l in status.get("traceback", "").strip().splitlines() if l.strip()]
            row["error"] = lines[-1][:300] if lines else "unknown"
        elif status["status"] == "skipped":
            row["error"] = status.get("reason", "")
        summary = read_json(run / "summary.json")
        if status["status"] == "complete" and summary:
            reqs = [json.loads(l) for l in (run / "requests.jsonl").read_text().splitlines()]
            requests[(row["config_id"], row["concurrency"])] = reqs
            lat = [r["latency_s"] for r in reqs]
            ttft = [r["ttft_s"] for r in reqs]
            tpot = [(r["latency_s"] - r["ttft_s"]) / (r["output_tokens"] - 1) for r in reqs if r["output_tokens"] > 1]
            spec = summary["spec_totals"]
            row.update({
                "num_requests": summary["num_requests"], "output_tokens": summary["output_tokens"],
                "wall_s": summary["wall_seconds"],
                "output_tok_per_s": summary["output_tokens"] / summary["wall_seconds"],
                "req_per_s": summary["num_requests"] / summary["wall_seconds"],
                "latency_mean_s": mean(lat), "latency_p50_s": pct(lat, .5), "latency_p90_s": pct(lat, .9),
                "ttft_mean_s": mean(ttft), "ttft_p50_s": pct(ttft, .5),
                "tpot_mean_ms": mean(tpot) * 1000 if tpot else None,
                "num_drafts": spec["drafts"], "num_draft_tokens": spec["draft_tokens"],
                "num_accepted_tokens": spec["accepted"],
                "draft_acceptance_rate": ratio(spec["accepted"], spec["draft_tokens"]),
                "mean_acceptance_length": 1 + spec["accepted"] / spec["drafts"] if spec["drafts"] else None,
            })
            for i, value in enumerate(spec["per_pos"][:MAX_POS]):
                row[f"accept_rate_pos{i}"] = ratio(value, spec["drafts"])
        runs.append(row)
    return runs, requests


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def add_comparisons(runs, requests):
    base = {r["concurrency"]: r for r in runs if r["config_id"] == "baseline" and r["status"] == "complete"}
    base_tokens = {}
    for (cid, c), reqs in requests.items():
        if cid == "baseline":
            base_tokens[c] = {r["prompt_id"]: r["token_ids"] for r in reqs}
    any_base = next(iter(base_tokens.values()), {})
    for row in runs:
        b = base.get(row["concurrency"])
        if row["status"] != "complete" or not b:
            continue
        row["speedup_tok_per_s"] = ratio(row["output_tok_per_s"], b["output_tok_per_s"])
        row["speedup_latency"] = ratio(b["latency_mean_s"], row["latency_mean_s"])
        row["speedup_tpot"] = ratio(b["tpot_mean_ms"], row["tpot_mean_ms"])
        reference = base_tokens.get(row["concurrency"]) or any_base
        reqs = requests[(row["config_id"], row["concurrency"])]
        pairs = [(r["token_ids"], reference[r["prompt_id"]]) for r in reqs if r["prompt_id"] in reference]
        if pairs:
            row["greedy_exact_match_frac"] = sum(a == b for a, b in pairs) / len(pairs)
            row["greedy_prefix_match_frac"] = mean([common_prefix(a, b) / max(len(b), 1) for a, b in pairs])


def request_rows(runs, requests):
    meta = {(r["config_id"], r["concurrency"]): r for r in runs}
    rows = []
    for (cid, c), reqs in sorted(requests.items()):
        run = meta[(cid, c)]
        for r in reqs:
            spec = r.get("spec") or {}
            drafts = spec.get("drafts")
            rows.append({
                "config_id": cid, "method": run["method"], "drafter": run["drafter"], "k": run["k"],
                "concurrency": c, "index": r["index"], "instance_id": r["instance_id"], "repo": r["repo"],
                "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"],
                "finish_reason": r["finish_reason"], "latency_s": r["latency_s"], "ttft_s": r["ttft_s"],
                "tpot_ms": 1000 * (r["latency_s"] - r["ttft_s"]) / (r["output_tokens"] - 1) if r["output_tokens"] > 1 else None,
                "num_drafts": drafts, "num_draft_tokens": spec.get("draft_tokens"),
                "num_accepted_tokens": spec.get("accepted"),
                "mean_acceptance_length": 1 + spec["accepted"] / drafts if drafts else None,
                "draft_acceptance_rate": ratio(spec.get("accepted"), spec.get("draft_tokens")),
            })
    return rows


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def sanity(runs, requests):
    issues, notes = [], []
    done = [r for r in runs if r["status"] == "complete"]
    for r in runs:
        if r["status"] in ("failed", "starting"):
            issues.append(f"`{r['config_id']}` c={r['concurrency']} {r['status']}: {r['error'] or 'no status update (crashed/timeout?)'}")
    base = sorted((r for r in done if r["config_id"] == "baseline"), key=lambda r: r["concurrency"])
    if not base:
        issues.append("No completed baseline: speedups cannot be computed.")
    for lo, hi in zip(base, base[1:]):
        if hi["output_tok_per_s"] <= lo["output_tok_per_s"]:
            issues.append(f"Baseline throughput did not rise from c={lo['concurrency']} to c={hi['concurrency']}: noisy/shared GPU?")
    for r in done:
        tag = f"`{r['config_id']}` c={r['concurrency']}"
        if r["method"] == "none":
            continue
        mal = r.get("mean_acceptance_length")
        if not r["num_drafts"]:
            issues.append(f"{tag}: speculation enabled but zero drafts recorded.")
            continue
        if not 1 <= mal <= r["k"] + 1 + 1e-9:
            issues.append(f"{tag}: mean acceptance length {mal:.2f} outside [1, k+1={r['k'] + 1}].")
        if r["method"] != "suffix" and r["num_draft_tokens"] != r["num_drafts"] * r["k"]:
            notes.append(f"{tag}: draft tokens {r['num_draft_tokens']} != drafts*k ({r['num_drafts'] * r['k']}) (variable-length drafting or padding).")
        s = r.get("speedup_tok_per_s")
        if s and s > mal * 1.05:
            issues.append(f"{tag}: speedup {s:.2f}x exceeds mean acceptance length {mal:.2f}; physically implausible, check timing.")
        m = r.get("greedy_exact_match_frac")
        if m is not None and r["concurrency"] == 1 and m < 0.8:
            issues.append(f"{tag}: only {m:.0%} of greedy outputs match baseline (expect most to match; bf16 drift explains a few).")
        reqs = requests.get((r["config_id"], r["concurrency"]), [])
        if r["concurrency"] == 1 and reqs and all(q.get("spec") for q in reqs):
            summed = sum(q["spec"]["accepted"] for q in reqs)
            if summed != r["num_accepted_tokens"]:
                issues.append(f"{tag}: per-request accepted tokens ({summed}) do not reconcile with run total ({r['num_accepted_tokens']}).")
    by_cfg = {}
    for r in done:
        by_cfg.setdefault(r["config_id"], {})[r["concurrency"]] = r
    for cid, levels in by_cfg.items():
        cs = sorted(levels)
        if cid == "baseline" or len(cs) < 2:
            continue
        lo, hi = levels[cs[0]].get("speedup_tok_per_s"), levels[cs[-1]].get("speedup_tok_per_s")
        if lo and hi and hi > lo * 1.1:
            notes.append(f"`{cid}`: speedup grows with concurrency ({lo:.2f}x -> {hi:.2f}x); unusual, since spec decode usually helps most at low load.")
    return issues, notes


def report(runs, requests, issues, notes):
    lines = ["# Speculator sweep: Qwen3-8B on SWE-bench Verified", ""]
    done = [r for r in runs if r["status"] == "complete"]
    gpus = sorted({r["gpu"] for r in done if r["gpu"]})
    lines += [f"Completed {len(done)}/{len(runs)} runs; GPU: {', '.join(gpus) or '-'}; "
              f"vLLM {', '.join(sorted({r['vllm_version'] for r in done if r['vllm_version']})) or '-'}.", ""]
    for c in sorted({r["concurrency"] for r in done}):
        lines += [f"## Concurrency {c}", "",
                  "| config | k | tok/s | speedup | TPOT ms | accept len | accept rate | greedy match |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in sorted((r for r in done if r["concurrency"] == c), key=lambda r: -(r.get("speedup_tok_per_s") or 0)):
            lines.append(f"| {r['config_id']} | {r['k']} | {fmt(r['output_tok_per_s'], 1)} | {fmt(r.get('speedup_tok_per_s'))}x | "
                         f"{fmt(r.get('tpot_mean_ms'), 1)} | {fmt(r.get('mean_acceptance_length'))} | "
                         f"{fmt(r.get('draft_acceptance_rate'))} | {fmt(r.get('greedy_exact_match_frac'))} |")
        lines.append("")
    best = {}
    for r in done:
        if r["method"] != "none" and r.get("speedup_tok_per_s"):
            key = (r["method"], r["concurrency"])
            if key not in best or r["speedup_tok_per_s"] > best[key]["speedup_tok_per_s"]:
                best[key] = r
    if best:
        lines += ["## Best k per method", "", "| method | concurrency | best config | speedup |", "|---|---|---|---|"]
        for (method, c), r in sorted(best.items()):
            lines.append(f"| {method} | {c} | {r['config_id']} | {fmt(r['speedup_tok_per_s'])}x |")
        lines.append("")
    lines += ["## Sanity checks", ""]
    lines += [f"- FAIL: {i}" for i in issues] or ["- All hard checks passed."]
    lines += [f"- note: {n}" for n in notes]
    skipped = [r for r in runs if r["status"] == "skipped"]
    if skipped:
        lines += ["", "## Skipped", ""] + sorted({f"- `{r['config_id']}`: {r['error']}" for r in skipped})
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    runs, requests = load(args.campaign)
    if not runs:
        raise SystemExit(f"No runs under {args.campaign}")
    add_comparisons(runs, requests)
    runs.sort(key=lambda r: (r["concurrency"], r["method"], r["config_id"]))
    write_csv(args.campaign / "runs.csv", runs)
    write_csv(args.campaign / "requests.csv", request_rows(runs, requests))
    issues, notes = sanity(runs, requests)
    (args.campaign / "sanity_report.md").write_text(report(runs, requests, issues, notes))
    print(f"Wrote runs.csv ({len(runs)} rows), requests.csv, sanity_report.md; {len(issues)} failed checks", flush=True)


if __name__ == "__main__":
    main()
