"""Bounded, resumable training on a named Parquet corpus and one tokenizer."""

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from rope_research.data.download import sha256_file
from rope_research.model import Decoder, ModelConfig
from rope_research.tokenization.prefix import PrefixCodec


def examples(corpus, tokenizer, codec, context):
    splits = {"train": [], "validation": []}
    bos, eos = (tokenizer.token_to_id(piece) for piece in ("[BOS]", "[EOS]"))
    for row in pq.read_table(corpus, columns=["text", "split"]).to_pylist():
        if row["split"] not in splits:
            continue
        tokens = tokenizer.encode(row["text"], add_special_tokens=False).ids
        if len(tokens) + 1 > context or not codec.reconstructs(tokens, row["text"]):
            continue
        ids = [bos, *tokens, eos]
        splits[row["split"]].append((ids, codec.positions(ids), len(row["text"].encode())))
    if not all(splits.values()):
        raise ValueError("pilot needs train and validation documents that fit the context")
    return splits


def loss_for(model, sample, device):
    ids, starts, _ = sample
    inputs = torch.tensor([ids[:-1]], device=device)
    labels = torch.tensor(ids[1:], device=device)
    coordinates = torch.tensor([starts[:-1]], device=device)
    return F.cross_entropy(model(inputs, starts=coordinates)[0], labels)


def run(args):
    if args.steps < 1 or args.accumulate < 1:
        raise ValueError("steps and accumulation must be positive")
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    amp = device.type == "cuda"
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    codec = PrefixCodec(tokenizer)
    data = examples(args.corpus, tokenizer, codec, args.context)
    scale = args.scale if args.scale is not None else 1.0
    if args.mode != "standard" and args.scale is None:
        training = data["train"]
        char_scale = sum(len(codec.decode(s[0])) for s in training) / sum(
            len(s[0]) - 2 for s in training
        )
        scale = char_scale
        if args.mode == "rescaled":
            xy = xx = 0.0
            for ids, starts, _ in training:
                for index, start in enumerate(starts[:len(ids) - 1]):
                    xy += index * start / char_scale
                    xx += index * index
            scale = xx / xy
    config = ModelConfig(context=args.context, mode=args.mode, scale=scale)
    model = Decoder(config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda step: min((step + 1) / 5, 1.0) * (1 - 0.9 * step / args.steps)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp and dtype == torch.float16)
    order = torch.randperm(len(data["train"]), generator=torch.Generator().manual_seed(args.seed))
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.pt"
    identity = {
        "model": asdict(config), "seed": args.seed, "steps": args.steps,
        "accumulate": args.accumulate, "device": args.device, "precision": str(dtype) if amp else "fp32",
        "corpus_sha256": sha256_file(args.corpus), "tokenizer_sha256": sha256_file(args.tokenizer),
    }
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("checkpoint configuration or input hashes changed")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        history = state["history"]
    resumed_from = len(history)
    for step in range(resumed_from, min(args.steps, args.stop_after or args.steps)):
        start = time.perf_counter()
        optim.zero_grad(set_to_none=True)
        tokens = byte_count = attention_pairs = 0
        losses = []
        for micro in range(args.accumulate):
            idx = order[(step * args.accumulate + micro) % len(order)]
            sample = data["train"][idx]
            with torch.autocast(device.type, enabled=amp, dtype=dtype):
                loss = loss_for(model, sample, device)
            scaler.scale(loss / args.accumulate).backward()
            losses.append(loss.detach())
            tokens += len(sample[0]) - 1
            attention_pairs += (len(sample[0]) - 1) ** 2
            byte_count += sample[2]
        scaler.unscale_(optim)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not math.isfinite(float(norm)):
            raise FloatingPointError(f"nonfinite gradient at step {step + 1}")
        scaler.step(optim)
        scaler.update()
        schedule.step()
        history.append({
            "step": step + 1, "loss": float(torch.stack(losses).mean()), "grad_norm": float(norm),
            "tokens": tokens, "bytes": byte_count, "seconds": time.perf_counter() - start,
            "estimated_flops": 6 * parameters * tokens + 12 * config.layers * config.width * attention_pairs,
            "peak_allocated": torch.cuda.max_memory_allocated() if amp else None,
            "peak_reserved": torch.cuda.max_memory_reserved() if amp else None,
        })
        if (step + 1) % 10 == 0 or step + 1 == min(args.steps, args.stop_after or args.steps):
            partial = checkpoint.with_suffix(".partial")
            torch.save({
                "identity": identity, "history": history, "model": model.state_dict(),
                "optim": optim.state_dict(), "schedule": schedule.state_dict(),
                "scaler": scaler.state_dict(),
            }, partial)
            partial.replace(checkpoint)
    model.eval()
    validation = data["validation"][:32]
    with torch.inference_mode(), torch.autocast(device.type, enabled=amp, dtype=dtype):
        score = sum(float(loss_for(model, sample, device)) for sample in validation)
        model.generate([validation[0][0][0]], 16, codec=codec)  # Warm up before timing.
        if amp:
            torch.cuda.synchronize()
        start = time.perf_counter()
        generated = model.generate([validation[0][0][0]], 32, codec=codec)
        if amp:
            torch.cuda.synchronize()
        generation_rate = (len(generated) - 1) / (time.perf_counter() - start)
    seconds = sum(row["seconds"] for row in history)
    report = {
        "identity": identity, "resumed_from": resumed_from,
        "parameters": parameters, "history": history,
        "validation_documents": len(validation), "validation_document_mean_nll": score / len(validation),
        "checkpoint_bytes": checkpoint.stat().st_size, "checkpoint_sha256": sha256_file(checkpoint),
        "optimizer_seconds": seconds, "tokens_per_second": sum(row["tokens"] for row in history) / seconds,
        "bytes_per_second": sum(row["bytes"] for row in history) / seconds,
        "inference_tokens_per_second": generation_rate,
        "estimated_flops": sum(row.get("estimated_flops", 0) for row in history),
        "peak_allocated": torch.cuda.max_memory_allocated() if amp else None,
        "peak_reserved": torch.cuda.max_memory_reserved() if amp else None,
    }
    (args.output / "pilot.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("corpus", "tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mode", choices=["standard", "character", "rescaled"], default="standard")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--scale", type=float)
    parser.add_argument("--context", type=int, choices=[256, 512], default=256)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
