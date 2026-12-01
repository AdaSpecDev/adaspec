"""Speculator grid for Qwen3-8B: each method is a function of its own parameters.

Every entry maps a stable config id to a vLLM `speculative_config` (None for the
target-only baseline). Drafters are pinned to the Hugging Face revisions checked
on 2026-11-30 so reruns use identical weights.
"""

import json

TARGET = "Qwen/Qwen3-8B"

# name -> (repo, revision). qwen3_0p6b comes from experiment.json.
DRAFTERS = {
    "redhat_eagle3": ("RedHatAI/Qwen3-8B-speculator.eagle3", "08610ffa01dd9f16731fe8f627b85905b6aa51c4"),
    "angelslim_eagle3": ("AngelSlim/Qwen3-8B_eagle3", "9629dfce7a4a10564dd48d3e5485c3976095653c"),
    "redhat_peagle": ("RedHatAI/Qwen3-8B-speculator.peagle", "9cb73539f7c6cea840c46f5a8f09180dafd2f574"),
    "redhat_dflash": ("RedHatAI/Qwen3-8B-speculator.dflash", "1a11b170eb65c8a62c80ecd01dfe22a5907298e6"),
    # Unofficial EAGLE-1 head (40 downloads); best effort, may fail to load.
    "tengyunw_eagle": ("Tengyunw/qwen3_8b_eagle2_v0", "16b967218adafc9e99689b6c1a334ad5c5a63b9b"),
}

CONCURRENCY = (1, 8, 32)


def _entry(method, drafter, k, spec, note=""):
    return {"method": method, "drafter": drafter, "k": k, "spec": spec, "note": note}


def build_grid():
    grid = {"baseline": _entry("none", None, 0, None)}
    for k in (2, 4, 8):
        for lo, hi in ((1, 3), (2, 5)):
            grid[f"ngram_k{k}_n{lo}-{hi}"] = _entry("ngram", None, k, {
                "method": "ngram", "num_speculative_tokens": k,
                "prompt_lookup_min": lo, "prompt_lookup_max": hi})
    for k in (4, 8, 16):
        grid[f"suffix_k{k}"] = _entry("suffix", None, k, {
            "method": "suffix", "num_speculative_tokens": k},
            "needs arctic-inference==0.1.1; k is a cap, drafts are variable length")
    for k in (2, 3, 5):
        grid[f"draft0.6b_k{k}"] = _entry("draft_model", "qwen3_0p6b", k, {
            "method": "draft_model", "model": "@qwen3_0p6b", "num_speculative_tokens": k})
    for k in (1, 2, 3, 5, 7):
        grid[f"eagle3_redhat_k{k}"] = _entry("eagle3", "redhat_eagle3", k, {
            "method": "eagle3", "model": "@redhat_eagle3", "num_speculative_tokens": k},
            "trained for k=3")
    for k in (3, 5):
        grid[f"eagle3_angelslim_k{k}"] = _entry("eagle3", "angelslim_eagle3", k, {
            "method": "eagle3", "model": "@angelslim_eagle3", "num_speculative_tokens": k})
    for k in (3, 5, 7):
        grid[f"peagle_redhat_k{k}"] = _entry("eagle3_parallel", "redhat_peagle", k, {
            "method": "eagle3", "model": "@redhat_peagle", "num_speculative_tokens": k,
            "parallel_drafting": True}, "P-EAGLE: all k drafts in one pass; trained for k=7")
    for k in (7, 15):
        grid[f"dflash_redhat_k{k}"] = _entry("dflash", "redhat_dflash", k, {
            "method": "dflash", "model": "@redhat_dflash", "num_speculative_tokens": k},
            "parallel block drafter; trained for k=15")
    grid["eagle_tengyunw_k3"] = _entry("eagle", "tengyunw_eagle", 3, {
        "method": "eagle", "model": "@tengyunw_eagle", "num_speculative_tokens": 3},
        "unofficial EAGLE-1 checkpoint; best effort")
    grid["mtp_k1"] = _entry("mtp", None, 1, None,
        "SKIP: Qwen3-8B is dense and ships no MTP head, so method=mtp is not applicable")
    return grid


GRID = build_grid()


def resolve(spec, paths):
    """Replace '@drafter' placeholders with local snapshot paths."""
    if spec is None:
        return None
    spec = dict(spec)
    if isinstance(spec.get("model"), str) and spec["model"].startswith("@"):
        spec["model"] = paths[spec["model"][1:]]
    return spec


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--ids"]:
        print("\n".join(GRID))
    else:
        print(json.dumps(GRID, indent=2))
