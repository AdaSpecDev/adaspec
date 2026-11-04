"""Freeze scaled sweep batch plans from the archived SWE-bench Verified prompts."""
import hashlib
import json
import os
import random
from pathlib import Path

ROOT = Path(os.environ["ADASPEC_STORAGE"])
DATA = ROOT / "data/pilot-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    prompts = [json.loads(l) for l in (DATA / "prompts.jsonl").read_text().splitlines()]
    short_pool = sorted((p for p in prompts if p["length"] <= 256), key=lambda p: p["prompt_id"])
    long_pool = sorted((p for p in prompts if p["length"] >= 1024), key=lambda p: p["prompt_id"])
    assert len(short_pool) >= 32 and len(long_pool) >= 32, (len(short_pool), len(long_pool))
    rng = random.Random(20261104)
    groups = []
    for batch_size in (8, 32):
        for long_count in sorted({0, batch_size // 8, batch_size // 4, batch_size // 2, batch_size * 7 // 8, batch_size}):
            shorts = rng.sample(short_pool, batch_size - long_count)
            longs = rng.sample(long_pool, long_count)
            members = shorts + longs
            ids = [p["prompt_id"] for p in members]
            frac = long_count / batch_size
            groups.append({
                "batch_plan_id": digest({"ids": ids, "batch_size": batch_size}),
                "family": f"b{batch_size}_long{int(round(frac * 100)):03d}",
                "batch_size": batch_size, "long_count": long_count,
                "prompt_ids": ids, "lengths": [p["length"] for p in members],
            })
    assert len(prompts) == 500
    for batch_size in (8, 32):
        ranked = sorted(prompts, key=lambda p: (p['length'], p['prompt_id']))
        mixed = []
        for i in range(len(ranked) // 2):
            mixed.extend((ranked[i], ranked[-1-i]))
        for layout, ordered in [('sorted', ranked), ('mixed', mixed)]:
            for offset in range(0, len(ordered), batch_size):
                members = ordered[offset:offset+batch_size]
                ids = [p['prompt_id'] for p in members]
                groups.append({'batch_plan_id': digest({'ids': ids, 'layout': layout, 'batch_size': batch_size}),
                    'family': f'coverage_{layout}_b{batch_size}_{offset}',
                    'batch_size': len(members), 'long_count': sum(p['length'] >= 1024 for p in members),
                    'prompt_ids': ids, 'lengths': [p['length'] for p in members]})
    assert {p['prompt_id'] for p in prompts} == {pid for g in groups for pid in g['prompt_ids']}
    out = DATA / "sweep_plans.json"
    out.write_text(json.dumps({
        "seed": 20261104, "short_rule": "length<=256", "long_rule": "length>=1024",
        "short_pool": len(short_pool), "long_pool": len(long_pool),
        "batch_sizes": [8, 32], "groups": groups,
    }, indent=2) + "\n")
    print(json.dumps({"groups": len(groups), "families": [g["family"] for g in groups]}), flush=True)


if __name__ == "__main__":
    main()
