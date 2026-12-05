"""Bounded context-size follow-up and equal-raw-target validation metrics."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from rope_research.data.download import sha256_file
from rope_research.model import Decoder, ModelConfig
from rope_research.phase5 import evaluate
from rope_research.phase5_analysis import plot
from rope_research.phase5_data import atomic_json, encode_rows, load_codec, load_frozen
from rope_research.phase6_audit import csv_table, read, require
from rope_research.phase6_pilots import execute


def keyed_windows(rows, tok, codec, context, cuts):
    output = defaultdict(list)
    for row in rows:
        length = len(tok.encode(row["text"], add_special_tokens=False).ids)
        density = length / max(1, len(row["text"]))
        level = ("low", "medium", "high")[np.searchsorted(cuts, density, side="right")]
        windows = list(encode_rows([row], tok, codec, context))
        output[level].extend(windows)
        output["all"].extend(windows)
    return output


def coverage(windows, cfg):
    scores, char_sum = 0, 0
    for window in windows:
        positions = window.starts[window.carried:len(window.ids) - int(window.eos)]
        scores += len(positions)
        char_sum += sum(x - window.starts[0] for x in positions)
    size = max(len(w.ids) for w in windows)
    largest_char_span = max(w.starts[-1] - w.starts[0] for w in windows)
    coordinate_range = largest_char_span if cfg.mode == "character" else size - 1
    return {
        "mean_prior_codepoint_start_span": char_sum / scores,
        "mean_attention_input_length": fmean(len(w.ids) for w in windows),
        "max_attention_input_length": size, "max_codepoint_start_span": largest_char_span,
        "max_position_range": coordinate_range / cfg.scale,
    }


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    tok, codec = load_codec(args.tokenizer, "bpe")
    train = load_frozen(args.corpus, args.frozen, args.tokenizer, "bpe", "train")
    validation = load_frozen(args.corpus, args.frozen, args.tokenizer, "bpe", "validation")
    cuts = np.quantile([len(tok.encode(r["text"], add_special_tokens=False).ids) / len(r["text"])
                       for r in train], [1/3, 2/3])
    device = torch.device("cuda")
    pad = tok.token_to_id("[PAD]")
    measurements, orders = [], set()
    for context in (128, 256, 512):
        data = keyed_windows(validation, tok, codec, context, cuts)
        for mode in ("standard", "character", "rescaled"):
            path = args.output / f"c{context}-{mode}"
            execute("phase5", corpus=args.corpus, frozen=args.frozen, tokenizer=args.tokenizer,
                    output=path, context=context, mode=mode, bytes=args.bytes)
            history = read(path / "run.json")
            orders.add((history["bytes"], history["identity"]["order_sha256"]))
            checkpoint = path / "checkpoint.pt"
            require(sha256_file(checkpoint) == history["checkpoint_sha256"], "context checkpoint mismatch")
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            cfg = ModelConfig(**state["identity"]["model"])
            model = Decoder(cfg).to(device)
            model.load_state_dict(state["model"])
            for group, windows in sorted(data.items()):
                result = evaluate(model, windows, pad, device, True, 8)["all"]
                measurements.append({
                    "context": context, "mode": mode, "density_group": group,
                    "validation_bpb": result["bpb"], "validation_bytes": result["bytes"],
                    "train_bytes": history["bytes"], "tokens_per_second": history["tokens_per_second"],
                    "peak_mib": history["peak_allocated"] / 2**20, "optimizer_seconds": history["seconds"],
                    "checkpoint_sha256": history["checkpoint_sha256"], **coverage(windows, cfg),
                })
            del model, state
            torch.cuda.empty_cache()
    require(len(orders) == 1, "raw training exposure differs")
    for group in ("all", "low", "medium", "high"):
        require(len({r["validation_bytes"] for r in measurements if r["density_group"] == group}) == 1,
                f"held-out targets differ in {group}")
    csv_table(args.output / "context.csv", measurements)
    for metric, label in (("validation_bpb", "Validation BPB"), ("peak_mib", "Peak allocated VRAM (MiB)"),
                          ("mean_prior_codepoint_start_span", "Mean prior code-point start span")):
        plot(args.output, "context-" + metric, {
            mode: [(r["context"], r[metric], r["validation_bytes"]) for r in measurements
                   if r["mode"] == mode and r["density_group"] == "all"]
            for mode in ("standard", "character", "rescaled")
        }, label, True)
    atomic_json(args.output / "context.json", {
        "cuts_train_only": cuts.tolist(), "frozen_validation_sha256": sha256_file(args.frozen / "validation.json"),
        "runs": 9, "measurement_sha256": sha256_file(args.output / "context.csv"),
        "definition": "Code-point start span within each window at scored positions, excluding EOS.",
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("corpus", "frozen", "tokenizer", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--bytes", type=int, default=1_000_000)
    run(cli.parse_args())
