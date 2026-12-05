"""Real-data experiments with byte exposure and token-weighted optimization."""

import argparse
import hashlib
import math
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch
from torch.nn import functional as F

from rope_research.data.download import sha256_file
from rope_research.model import Decoder, ModelConfig
from rope_research.phase5_data import (
    FAMILIES,
    atomic_json,
    encode_rows,
    fit_scales,
    load_codec,
    load_frozen,
    selected,
)


def batches(values, size):
    iterator = iter(values)
    while batch := list(islice(iterator, size)):
        yield batch


def tensors(group, pad, device):
    length = max(len(w.ids) for w in group)
    inputs, positions, targets = [], [], []
    for w in group:
        fill = length - len(w.ids)
        inputs.append(w.ids + [pad] * fill)
        positions.append([x - w.starts[0] for x in w.starts] + [0] * fill)
        targets.append(w.targets + [-100] * fill)
    x = torch.tensor(inputs, device=device)
    y = torch.tensor(targets, device=device)
    p = torch.tensor(positions, device=device)
    return x, y, p


def losses(model, group, pad, device, amp):
    x, y, starts = tensors(group, pad, device)
    # Right padding cannot influence earlier tokens under the causal mask.
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        scores = model(x, starts=starts)
        values = F.cross_entropy(
            scores.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
        ).view_as(y)
    return values


def bpb(nats, byte_count):
    if byte_count <= 0:
        raise ValueError("BPB denominator must be positive")
    return nats / (math.log(2) * byte_count)


@torch.inference_mode()
def evaluate(model, data, pad, device, amp, batch_size):
    model.eval()
    counts = defaultdict(lambda: defaultdict(float))
    for group in batches(sorted(data, key=lambda w: len(w.ids)), batch_size):
        values = losses(model, group, pad, device, amp).cpu()
        for w, loss in zip(group, values):
            end = len(w.ids) - int(w.eos)
            stats = counts[w.domain]
            stats["nats"] += float(loss[:end].double().sum())
            stats["eos_nats"] += float(loss[end]) if w.eos else 0.0
            stats["eos_targets"] += int(w.eos)
            stats["target_tokens"] += end - w.carried
            stats["bytes"] += w.scored_bytes
            stats["windows"] += 1
            stats["carried_inputs"] += w.carried
            stats["prior_token_sum"] += sum(range(w.carried + 1, end + 1))
    total = defaultdict(float)
    for domain in counts.values():
        for key, value in domain.items():
            total[key] += value
    counts["all"] = total
    return {
        k: {**v, "bpb": bpb(v["nats"], v["bytes"]), "nll_per_token": v["nats"] / v["target_tokens"],
            "mean_prior_tokens": v["prior_token_sum"] / v["target_tokens"]}
        for k, v in counts.items()
    }


def gpu_status():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=4,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        temperature, utilization, memory = map(int, result.stdout.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}
    return {"temperature_c": temperature, "utilization_pct": utilization, "device_memory_mib": memory}


def cost(group, micro, parameters, config):
    slots = sum(len(g) * max(len(w.ids) for w in g) for g in batches(group, micro))
    pairs = sum(len(g) * max(len(w.ids) for w in g)**2 for g in batches(group, micro))
    return slots, 6 * parameters * slots + 12 * config.layers * config.width * pairs


def run(args):
    if args.micro < 1 or args.effective < args.micro:
        raise ValueError("require 1 <= micro <= effective")
    if args.save_every < 1 or (args.stop_after is not None and args.stop_after < 1):
        raise ValueError("checkpoint and stop intervals must be positive")
    if args.flops is not None and args.flops <= 0:
        raise ValueError("FLOP budget must be positive")
    device = torch.device(args.device)
    amp = device.type == "cuda"
    if amp and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required for this pilot")
    if not amp:
        torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    tok, codec = load_codec(args.tokenizer, args.family)
    if tok.get_vocab_size() != 8192:
        raise ValueError("Phase V requires an 8192-entry frozen tokenizer")
    pad = tok.token_to_id("[PAD]")
    rows = load_frozen(args.corpus, args.frozen, args.tokenizer, args.family, "train")
    documents = list(selected(rows, args.seed, args.bytes))
    training = list(encode_rows(documents, tok, codec, args.context))
    scale = fit_scales(rows, tok, codec)[args.mode]
    initial = None
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        original = initial["identity"]
        if (original["model"]["mode"] != args.mode or original["model"]["context"] != args.context
                or original["seed"] != args.seed or original["family"] != args.family
                or original["tokenizer_sha256"] != sha256_file(args.tokenizer)
                or len(initial["history"]) != original["planned_steps"]):
            raise ValueError("initial checkpoint must be complete and match model and tokenizer identity")
        scale = original["model"]["scale"]
    config = ModelConfig(context=args.context, mode=args.mode, scale=scale)
    model = Decoder(config).to(device)
    if initial is not None:
        model.load_state_dict(initial["model"])
    parameters = sum(p.numel() for p in model.parameters())
    updates = [sorted(batch, key=lambda w: len(w.ids)) for batch in batches(training, args.effective)]
    step_costs = [cost(group, args.micro, parameters, config) for group in updates]
    if args.flops is not None:
        total = 0
        limit = 0
        for _, flops in step_costs:
            if total + flops > args.flops:
                break
            total += flops
            limit += 1
        if not limit:
            raise ValueError("FLOP budget cannot fit one optimizer step")
        if limit == len(updates) and total < args.flops:
            raise ValueError("increase --bytes to provide a longer candidate raw sequence")
        updates, step_costs = updates[:limit], step_costs[:limit]
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=amp)
    warmup = min(20, max(1, len(updates) // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda i: min(1, (i + 1) / warmup) * (1 - 0.9 * i / len(updates))
    )
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.pt"
    identity = {
        "version": 1, "model": asdict(config), "family": args.family, "seed": args.seed,
        "micro": args.micro, "effective": args.effective, "bytes_budget": args.bytes,
        "flop_budget": args.flops, "planned_steps": len(updates), "precision": "bf16" if amp else "fp32",
        "corpus_sha256": sha256_file(args.corpus), "tokenizer_sha256": sha256_file(args.tokenizer),
        "train_subset_sha256": sha256_file(args.frozen / "train.json"),
        "validation_subset_sha256": sha256_file(args.frozen / "validation.json"),
        "order_sha256": hashlib.sha256("".join(r["sha256"] for r in documents).encode()).hexdigest(),
        **({"initial_checkpoint_sha256": sha256_file(args.init_checkpoint)} if initial is not None else {}),
    }
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("checkpoint input identity changed")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
    resumed = len(history)
    end = min(len(updates), args.stop_after or len(updates))
    if amp:
        torch.cuda.reset_peak_memory_stats()
    wall_start = time.perf_counter()
    for i in range(resumed, end):
        status = gpu_status() if amp and (i == resumed or (i + 1) % 25 == 0) else {}
        if status.get("temperature_c", 0) >= args.max_temperature:
            raise RuntimeError(f"GPU thermal stop before step {i + 1}: {status}")
        tick = time.perf_counter()
        group = updates[i]
        optim.zero_grad(set_to_none=True)
        weight = sum(len(w.targets) - w.carried for w in group)
        total_loss = torch.zeros((), device=device)
        for batch in batches(group, args.micro):
            batch_loss = losses(model, batch, pad, device, amp).sum()
            (batch_loss / weight).backward()
            total_loss += batch_loss.detach()
        grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0))
        if not math.isfinite(grad):
            raise FloatingPointError(f"non-finite gradient at step {i + 1}")
        optim.step()
        scheduler.step()
        nats = float(total_loss)
        domains = defaultdict(lambda: {"bytes": 0, "tokens": 0})
        for w in group:
            domains[w.domain]["bytes"] += w.scored_bytes
            domains[w.domain]["tokens"] += len(w.targets) - w.carried
        slots, flops = step_costs[i]
        history.append({
            "step": i + 1, "nats": nats, "tokens": weight, "grad_norm": grad,
            "bytes": sum(w.scored_bytes for w in group), "seconds": time.perf_counter() - tick,
            "padding": slots - sum(len(w.ids) for w in group),
            "carried_tokens": sum(w.carried for w in group), "eos_tokens": sum(w.eos for w in group),
            "max_sequence": max(len(w.ids) for w in group), "estimated_flops": flops, "domains": dict(domains),
            "peak_allocated": torch.cuda.max_memory_allocated() if amp else 0,
            "peak_reserved": torch.cuda.max_memory_reserved() if amp else 0,
            **status,
        })
        if (i + 1) % args.save_every == 0 or i + 1 == end:
            temporary = checkpoint.with_suffix(".partial")
            torch.save({"identity": identity, "model": model.state_dict(), "optim": optim.state_dict(),
                        "scheduler": scheduler.state_dict(), "history": history}, temporary)
            temporary.replace(checkpoint)
        if (i + 1) % 100 == 0:
            print(args.output.name, i + 1, "/", len(updates), flush=True)
    wall_seconds = time.perf_counter() - wall_start
    stats = {k: sum(h[k] for h in history) for k in (
        "bytes", "tokens", "nats", "seconds", "padding", "carried_tokens", "eos_tokens", "estimated_flops"
    )}
    domains = defaultdict(lambda: {"bytes": 0, "tokens": 0})
    for h in history:
        for domain, counts in h["domains"].items():
            for key, value in counts.items():
                domains[domain][key] += value
    if args.flops is None and len(history) == len(updates) and stats["bytes"] != sum(r["utf8_bytes"] for r in documents):
        raise ValueError("processed exposure disagrees with raw plan")
    report = {
        "identity": identity, **stats, "parameters": parameters, "history": history,
        "complete": len(history) == len(updates), "resumed_from": resumed,
        "bytes_per_second": stats["bytes"] / stats["seconds"], "tokens_per_second": stats["tokens"] / stats["seconds"],
        "segment_wall_seconds": wall_seconds, "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": sha256_file(checkpoint), "domain_exposure": domains,
        "candidate_documents": len(documents), "available_train_bytes": sum(r["utf8_bytes"] for r in rows),
        "repeat_documents_in_plan": len(documents) - len({r["sha256"] for r in documents}),
        "peak_allocated": max(h["peak_allocated"] for h in history),
        "peak_reserved": max(h["peak_reserved"] for h in history),
    }
    if report["complete"] and not args.no_eval:
        val = load_frozen(args.corpus, args.frozen, args.tokenizer, args.family, "validation")
        report["validation"] = evaluate(
            model, encode_rows(val, tok, codec, args.context), pad, device, amp, max(args.micro, 8),
        )
    atomic_json(args.output / "run.json", report)
    print(args.output.name, stats["bytes"], round(report["tokens_per_second"]), report["complete"], flush=True)


def parser():
    cli = argparse.ArgumentParser()
    for name in ("corpus", "tokenizer", "frozen", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--family", choices=FAMILIES, default="bpe")
    cli.add_argument("--mode", choices=["standard", "character", "rescaled"], default="standard")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--context", type=int, choices=[128, 256, 512], default=256)
    cli.add_argument("--bytes", type=int, default=1_000_000)
    cli.add_argument("--flops", type=int)
    cli.add_argument("--micro", type=int, default=8)
    cli.add_argument("--effective", type=int, default=8)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--save-every", type=int, default=100)
    cli.add_argument("--stop-after", type=int)
    cli.add_argument("--no-eval", action="store_true")
    cli.add_argument("--max-temperature", type=int, default=82)
    cli.add_argument("--init-checkpoint", type=Path)
    return cli


if __name__ == "__main__":
    run(parser().parse_args())
