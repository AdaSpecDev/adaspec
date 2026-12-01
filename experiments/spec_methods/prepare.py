"""Download pinned target/drafters and freeze the SWE-bench prompt sample (CPU node)."""

import json
import os
from pathlib import Path
import random
import subprocess
import sys

from huggingface_hub import snapshot_download

from grid import DRAFTERS

ROOT = Path(os.environ["ADASPEC_STORAGE"])
PILOT = ROOT / "data/pilot-v1"
OUT = ROOT / "data/spec-methods-v1"
REPO = Path(__file__).resolve().parents[2]


def main(num_prompts=64, num_warmup=4, min_len=128, max_len=4096, seed=20261130):
    OUT.mkdir(parents=True, exist_ok=True)
    if not (PILOT / "prompts.jsonl").exists():
        # Reuse the team's SWE-bench Verified prompt builder (issue text, no thinking).
        subprocess.run([sys.executable, str(REPO / "experiments/psc_pilot/prepare.py")], check=True)
    config = json.loads((REPO / "experiment.json").read_text())["models"]
    paths = {
        "target": snapshot_download(config["target"]["name"], revision=config["target"]["revision"]),
        "qwen3_0p6b": snapshot_download(config["draft"]["name"], revision=config["draft"]["revision"]),
    }
    revisions = {"target": config["target"], "qwen3_0p6b": config["draft"]}
    for name, (repo, revision) in DRAFTERS.items():
        try:
            paths[name] = snapshot_download(repo, revision=revision)
            revisions[name] = {"name": repo, "revision": revision}
        except Exception as error:  # keep going; bench marks configs using it as failed
            print(f"WARNING: could not download {repo}: {error}", flush=True)
    (OUT / "models.json").write_text(json.dumps({"paths": paths, "revisions": revisions}, indent=2) + "\n")

    prompts = [json.loads(line) for line in (PILOT / "prompts.jsonl").read_text().splitlines()]
    eligible = sorted((p for p in prompts if min_len <= p["length"] <= max_len), key=lambda p: p["prompt_id"])
    chosen = random.Random(seed).sample(eligible, num_prompts + num_warmup)
    with (OUT / "prompts.jsonl").open("w") as stream:
        for index, prompt in enumerate(chosen):
            stream.write(json.dumps({
                "index": index, "role": "warmup" if index < num_warmup else "measured",
                "prompt_id": prompt["prompt_id"], "instance_id": prompt["source_record_id"],
                "repo": prompt["repo"], "length": prompt["length"],
                "prompt_token_ids": prompt["prompt_token_ids"],
            }) + "\n")
    (OUT / "sample.json").write_text(json.dumps({
        "seed": seed, "num_prompts": num_prompts, "num_warmup": num_warmup,
        "length_range": [min_len, max_len], "eligible": len(eligible),
        "source": json.loads((PILOT / "source.json").read_text()),
    }, indent=2) + "\n")
    print(f"PREPARED {OUT} ({num_prompts} measured + {num_warmup} warmup prompts)", flush=True)


if __name__ == "__main__":
    main()
