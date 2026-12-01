"""K-grid -> adaspec_cells.csv + lookup tables: batch-size-only policy vs context-aware oracle.

Policies compared per drafter, at each (concurrency, bucket) cell, by throughput:
  static_k3      : the team's fixed K=3 pilot setting
  bs_lookup      : one K per concurrency, chosen to maximise the geometric-mean
                   speedup across buckets (vLLM num_speculative_tokens_per_batch_size, tuned)
  context_oracle : best K for that (concurrency, bucket) cell
The oracle/bs_lookup gap is the most context-length information can add.
"""

import argparse
import csv
import json
import math
from pathlib import Path


def load(campaign):
    cells = []
    for path in sorted(campaign.glob("*/*_c*/summary.json")):
        s = json.loads(path.read_text())
        t = s["spec_totals"]
        req_path = path.parent / "requests.jsonl"  # absent in summary-only backups; TPOT is then blank
        reqs = [json.loads(l) for l in req_path.read_text().splitlines()] if req_path.exists() else []
        tpot = [(r["latency_s"] - r["ttft_s"]) / (r["output_tokens"] - 1) for r in reqs if r["output_tokens"] > 1]
        row = {"drafter": s["drafter"], "k": s["k"], "bucket": s["bucket"], "concurrency": s["concurrency"],
               "num_requests": s["num_requests"], "prompt_tokens_mean": s["prompt_tokens_mean"],
               "output_tokens": s["output_tokens"], "wall_s": s["wall_seconds"],
               "tok_per_s": s["output_tokens"] / s["wall_seconds"],
               "tpot_ms": 1000 * sum(tpot) / len(tpot) if tpot else None,
               "mean_acceptance_length": 1 + t["accepted"] / t["drafts"] if t["drafts"] else None,
               "draft_acceptance_rate": t["accepted"] / t["draft_tokens"] if t["draft_tokens"] else None}
        for i, v in enumerate(t["per_pos"]):
            row[f"accept_rate_pos{i}"] = v / t["drafts"] if t["drafts"] else None
        cells.append(row)
    return cells


def expand_k0(cells):
    """K=0 (no speculation) is shared by every drafter."""
    drafters = sorted({c["drafter"] for c in cells if c["k"] > 0})
    out = [c for c in cells if c["k"] > 0]
    for c in (c for c in cells if c["k"] == 0):
        out.extend(dict(c, drafter=d) for d in drafters)
    return out


def policies(cells):
    table = {}
    for c in cells:
        table.setdefault(c["drafter"], {}).setdefault((c["concurrency"], c["bucket"]), {})[c["k"]] = c["tok_per_s"]
    results = []
    for drafter, grid in table.items():
        concurrencies = sorted({cc for cc, _ in grid})
        buckets = sorted({b for _, b in grid})
        for cc in concurrencies:
            cell_maps = {b: grid.get((cc, b), {}) for b in buckets}
            ks = set.intersection(*(set(m) for m in cell_maps.values() if m)) if any(cell_maps.values()) else set()
            if 0 not in ks:
                continue

            def gmean_speedup(k):
                return math.exp(sum(math.log(cell_maps[b][k] / cell_maps[b][0]) for b in buckets if cell_maps[b]) / len(buckets))

            bs_k = max(sorted(ks), key=gmean_speedup)
            for b in buckets:
                m = cell_maps[b]
                if not m:
                    continue
                oracle_k = max(sorted(m), key=m.get)
                results.append({
                    "drafter": drafter, "concurrency": cc, "bucket": b, "k0_tok_per_s": m[0],
                    "static_k3_speedup": m[3] / m[0] if 3 in m else None,
                    "bs_lookup_k": bs_k, "bs_lookup_speedup": m[bs_k] / m[0],
                    "oracle_k": oracle_k, "oracle_speedup": m[oracle_k] / m[0],
                    "oracle_gain_over_bs_lookup_pct": 100 * (m[oracle_k] / m[bs_k] - 1)})
    return results


def write_csv(path, rows):
    fields = []
    for r in rows:
        fields.extend(k for k in r if k not in fields)
    with path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def f(v, d=2):
    return "-" if v is None else f"{v:.{d}f}"


def report(cells, pol):
    lines = ["# AdaSpec K-grid: does context length beat a batch-size lookup?", ""]
    for drafter in sorted({p["drafter"] for p in pol}):
        rows = [p for p in pol if p["drafter"] == drafter]
        lines += [f"## Drafter: {drafter}", "",
                  "| conc | bucket | K=0 tok/s | K=3 | bs-lookup K | bs-lookup | oracle K | oracle | oracle vs bs-lookup |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for p in sorted(rows, key=lambda p: (p["concurrency"], p["bucket"])):
            lines.append(f"| {p['concurrency']} | {p['bucket']} | {f(p['k0_tok_per_s'], 0)} | {f(p['static_k3_speedup'])}x | "
                         f"{p['bs_lookup_k']} | {f(p['bs_lookup_speedup'])}x | {p['oracle_k']} | {f(p['oracle_speedup'])}x | "
                         f"{f(p['oracle_gain_over_bs_lookup_pct'], 1)}% |")
        gains = [p["oracle_gain_over_bs_lookup_pct"] for p in rows]
        disagree = sum(p["oracle_k"] != p["bs_lookup_k"] for p in rows)
        lines += ["", f"Oracle picks a different K than the batch-size lookup in {disagree}/{len(rows)} cells; "
                  f"mean gain {sum(gains) / len(gains):.1f}%, max {max(gains):.1f}%.", ""]
    checks = []
    for c in cells:
        if c["k"] and c["mean_acceptance_length"] is not None and not 1 <= c["mean_acceptance_length"] <= c["k"] + 1 + 1e-9:
            checks.append(f"{c['drafter']} K={c['k']} {c['bucket']} c={c['concurrency']}: acceptance length out of range")
    base = {}
    for c in cells:
        if c["k"] == 0:
            base.setdefault(c["bucket"], []).append((c["concurrency"], c["tok_per_s"]))
    for b, pts in base.items():
        pts.sort()
        for (c1, t1), (c2, t2) in zip(pts, pts[1:]):
            if t2 < t1 * 0.98:
                checks.append(f"K=0 throughput fell from c={c1} to c={c2} in {b} bucket (noise or memory pressure)")
    lines += ["## Sanity checks", ""] + ([f"- FAIL: {x}" for x in checks] or ["- All checks passed."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    cells = load(args.campaign)
    if not cells:
        raise SystemExit("no cells yet")
    write_csv(args.campaign / "adaspec_cells.csv", sorted(cells, key=lambda c: (c["drafter"], c["k"], c["bucket"], c["concurrency"])))
    pol = policies(expand_k0(cells))
    write_csv(args.campaign / "adaspec_policies.csv", pol)
    (args.campaign / "adaspec_report.md").write_text(report(cells, pol))
    print(f"{len(cells)} cells, {len(pol)} policy rows", flush=True)


if __name__ == "__main__":
    main()
