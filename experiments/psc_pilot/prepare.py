"""Archive SWE-bench Verified, pin trace inventory, and freeze real prompt groups."""

import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
import pyarrow.parquet as pq
from transformers import AutoTokenizer


ROOT = Path(os.environ["ADASPEC_STORAGE"])
DATA = ROOT / "data/pilot-v1"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    config = json.loads((ROOT / "code/adaspec/experiment.json").read_text())
    model_paths = {}
    for role, model in config["models"].items():
        model_paths[role] = snapshot_download(
            model["name"], revision=model["revision"],
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
            max_workers=4,
        )
    save(DATA / "models.json", {"paths": model_paths, "config": config["models"]})

    dataset = "princeton-nlp/SWE-bench_Verified"
    lock_path = DATA / "source.json"
    if lock_path.exists():
        revision = json.loads(lock_path.read_text())["revision"]
    else:
        revision = api.dataset_info(dataset).sha
        save(lock_path, {"dataset": dataset, "revision": revision})
    raw = Path(snapshot_download(
        dataset, repo_type="dataset", revision=revision,
        local_dir=DATA / "raw/swebench", max_workers=4,
    ))
    parquet = sorted(raw.rglob("*.parquet"))
    if not parquet:
        raise RuntimeError("No SWE-bench Parquet files in snapshot")
    rows = [row for path in parquet for row in pq.read_table(path).to_pylist()]
    if len(rows) != 500 or len({r["instance_id"] for r in rows}) != 500:
        raise RuntimeError(f"Expected all 500 distinct Verified tasks; got {len(rows)}")
    checksums = {}
    for path in raw.rglob("*"):
        if path.is_file() and ".cache" not in path.parts:
            with path.open("rb") as stream:
                checksums[str(path.relative_to(raw))] = hashlib.file_digest(stream, "sha256").hexdigest()
    save(DATA / "source_checksums.json", checksums)
    tokenizer = AutoTokenizer.from_pretrained(model_paths["target"], local_files_only=True)
    prompts = []
    for row in rows:
        messages = [
            {"role": "system", "content": "You are a software engineer. Analyze the reported issue and propose a fix."},
            {"role": "user", "content": row["problem_statement"]},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        tokens = tokenizer.encode(text, add_special_tokens=False)
        prompts.append({
            "prompt_id": digest({"tokens": tokens, "model": config["models"]["target"]}),
            "source_record_id": row["instance_id"], "repo": row["repo"],
            "dataset_revision": revision, "variant": "issue_only_no_thinking",
            "prompt_text": text, "prompt_token_ids": tokens, "length": len(tokens),
        })
    with (DATA / "prompts.jsonl").open("w") as stream:
        for prompt in prompts:
            stream.write(json.dumps(prompt) + "\n")
    eligible = sorted((p for p in prompts if 128 <= p["length"] <= 12000), key=lambda p: (p["length"], p["prompt_id"]))
    if len(eligible) < 8:
        raise RuntimeError("Insufficient distinct prompts for pilot")
    short, long = eligible[:4], eligible[-4:]
    groups = []
    for family, group in (("all_short", short), ("all_long", long), ("two_short_two_long", short[:2] + long[:2])):
        ids = [p["prompt_id"] for p in group]
        groups.append({"batch_plan_id": digest(ids), "family": family, "prompt_ids": ids, "lengths": [p["length"] for p in group]})
    save(DATA / "batch_plans.json", groups)
    save(DATA / "preparation.json", {
        "status": "complete", "source_rows": len(rows), "eligible_rows": len(eligible),
        "selected_by": "four shortest and four longest eligible natural issue prompts; no padding or truncation",
        "min_long_to_max_short_ratio": min(p["length"] for p in long) / max(p["length"] for p in short),
        "groups": groups,
    })
    print(json.dumps({"prepared": True, "groups": groups}), flush=True)


if __name__ == "__main__":
    main()
