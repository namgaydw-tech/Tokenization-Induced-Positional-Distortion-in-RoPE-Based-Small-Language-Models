"""Rebuild executed tensor shapes and audit the Phase V arithmetic proxy."""

import argparse
from itertools import islice
from pathlib import Path

from rope_research.data.download import sha256_file
from rope_research.phase5 import batches
from rope_research.phase5_data import atomic_json, encode_rows, load_codec, load_frozen, selected
from rope_research.phase6_audit import csv_table, read, require


def audit(run_path, corpus, frozen, tokenizer, output):
    run = read(run_path)
    identity = run["identity"]
    require(run["complete"], "expected a complete training run")
    require(sha256_file(tokenizer) == identity["tokenizer_sha256"], "tokenizer differs")
    rows = load_frozen(corpus, frozen, tokenizer, identity["family"], "train")
    docs = selected(rows, identity["seed"], identity["bytes_budget"])
    tok, codec = load_codec(tokenizer, identity["family"])
    config = identity["model"]
    windows = encode_rows(docs, tok, codec, config["context"])
    updates = batches(windows, identity["effective"])
    steps = []
    for stat, update in zip(run["history"], islice(updates, len(run["history"])), strict=True):
        update.sort(key=lambda w: len(w.ids))
        shapes = [(len(group), max(len(w.ids) for w in group)) for group in batches(update, identity["micro"])]
        slots = sum(n * length for n, length in shapes)
        square = sum(n * length**2 for n, length in shapes)
        input_tokens = sum(len(w.ids) for w in update)
        forward = 2 * run["parameters"] * slots + 4 * config["layers"] * config["width"] * square
        backward = 2 * forward
        require(forward + backward == stat["estimated_flops"], f"FLOPs mismatch at step {stat['step']}")
        require(slots - input_tokens == stat["padding"], f"padding mismatch at step {stat['step']}")
        require(input_tokens - stat["tokens"] == stat["carried_tokens"], f"context mismatch at step {stat['step']}")
        steps.append({
            "step": stat["step"], "targets": stat["tokens"], "eos_targets": stat["eos_tokens"],
            "context_inputs": stat["carried_tokens"], "padding": stat["padding"], "slots": slots,
            "shapes": ";".join(f"{n}x{length}" for n, length in shapes),
            "attention_square": square, "forward_proxy": forward, "backward_proxy": backward,
        })
    output.mkdir(parents=True, exist_ok=True)
    csv_table(output / "executed-shapes.csv", steps)
    result = {
        "run_sha256": sha256_file(run_path), "steps": len(steps), "bytes": run["bytes"],
        "parameters": run["parameters"], "device_precision": identity["precision"],
        "estimated_flops": sum(s["forward_proxy"] + s["backward_proxy"] for s in steps),
        "optimizer_seconds": run["seconds"], "cap": identity["flop_budget"],
        "estimate_caveat": "Dense padded-shape proxy. Excludes optimizer and elementwise FLOPs. "
                           "Fused causal kernels need not execute this many arithmetic operations.",
    }
    atomic_json(output / "compute-audit.json", result)
    print(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("run", "corpus", "frozen", "tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    audit(args.run, args.corpus, args.frozen, args.tokenizer, args.output)
