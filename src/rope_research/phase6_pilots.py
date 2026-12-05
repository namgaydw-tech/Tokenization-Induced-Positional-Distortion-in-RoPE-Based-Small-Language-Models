"""Run bounded follow-up pilots after the primary GPU queue finishes."""

import argparse
import subprocess
import sys
from itertools import product
from pathlib import Path
from statistics import fmean

import pyarrow.parquet as pq
import torch

from rope_research.data.download import sha256_file
from rope_research.model import Decoder, ModelConfig
from rope_research.phase5_analysis import plot
from rope_research.phase5_data import atomic_json, load_codec
from rope_research.phase6_audit import read, require
from rope_research.phase6_compute import audit
from rope_research.phase6_retrieval import baseline, probes, score


def execute(module, **options):
    argv = [sys.executable, "-m", f"rope_research.{module}"]
    for key, value in options.items():
        if value is not None:
            argv.extend(("--" + key.replace("_", "-"), str(value)))
    subprocess.run(argv, check=True)


def validation_rows(corpus):
    for i, row in enumerate(pq.read_table(corpus).to_pylist()):
        if row["split"] != "validation":
            continue
        prompt, answer = row["text"].rsplit("\nAnswer: ", 1)
        answer = answer.strip()
        start = prompt.index(answer)
        yield {
            "sample_id": f"practice-val-{i}", "text": prompt, "question": prompt.rsplit("\n", 1)[1],
            "answer": answer, "anchor_a": [start, start + len(answer)],
            "character_distance": len(prompt) - start, "domain": "practice", "variant": i % 2,
        }


def practice(args, phase, out, entries):
    artifact = phase / "task-practice"
    corpus, frozen = artifact / "corpus.parquet", artifact / "frozen"
    raw = pq.read_table(corpus, columns=["template_family", "split"]).to_pylist()
    train = {r["template_family"] for r in raw if r["split"] == "train"}
    validation = {r["template_family"] for r in raw if r["split"] == "validation"}
    test = set(pq.read_table(args.benchmark, columns=["template_family"])["template_family"].to_pylist())
    require(not (train & validation or train & test or validation & test), "template families overlap")
    data = list(probes(validation_rows(corpus)))
    baseline(data)
    device = torch.device("cuda")
    candidates = {}
    budgets = (40_000, 199_140)
    for (name, mode), budget in product(entries, budgets):
        tok_path = args.tokenizers / "bpe/tokenizer.json"
        original = phase / "primary" / name / "checkpoint.pt"
        dest = out / f"{name}-practice-{budget}"
        if not (dest / "run.json").exists() or not read(dest / "run.json")["complete"]:
            execute("phase5", corpus=corpus, frozen=frozen, tokenizer=tok_path, output=dest,
                    init_checkpoint=original, mode=mode, bytes=budget)
        state = torch.load(dest / "checkpoint.pt", map_location="cpu", weights_only=True)
        require(state["identity"]["initial_checkpoint_sha256"] == sha256_file(original), "base changed")
        model = Decoder(ModelConfig(**state["identity"]["model"])).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        tok, codec = load_codec(tok_path, "bpe")
        full = [r for r in score(model, tok, codec, data, device) if r["control"] == "text"]
        require(len(full) == len(data), "practice-validation fit mismatch")
        candidates.setdefault(budget, []).append({
            "run": name, "raw_bytes": read(dest / "run.json")["bytes"], "validation_count": len(full),
            "candidate": fmean(r["candidate_correct"] for r in full), "exact": fmean(r["exact_match"] for r in full),
        })
    for runs in candidates.values():
        require(len({r["raw_bytes"] for r in runs}) == 1, "task-training exposures differ")
    selected = max(budgets, key=lambda b: (fmean(r["candidate"] for r in candidates[b]), -b))
    atomic_json(out / "practice-selection.json", {
        "chosen_target_bytes": selected, "runs": candidates,
        "rule": "maximize average practice-validation candidate accuracy across BPE modes; ties use fewer bytes",
        "practice_corpus_sha256": sha256_file(corpus), "frozen_benchmark_sha256": sha256_file(args.benchmark),
    })
    for name, _ in entries:
        tok_path = args.tokenizers / "bpe/tokenizer.json"
        for condition, checkpoint in (
            ("zero-shot", phase / "primary" / name / "checkpoint.pt"),
            ("task-trained", out / f"{name}-practice-{selected}" / "checkpoint.pt"),
        ):
            destination = out / f"{name}-{condition}-controls"
            if not (destination / "audit.json").exists():
                execute("phase6_retrieval", checkpoint=checkpoint, tokenizer=tok_path,
                        benchmark=args.benchmark, output=destination)
    plots = {}
    for name, _ in entries:
        for condition in ("zero-shot", "task-trained"):
            report = read(out / f"{name}-{condition}-controls/audit.json")
            plots[f"{name}/{condition}"] = [
                (f"{r['control']}/{r['fragmentation_variant']}", r["candidate_correct"], r["common"])
                for r in report["controls"] if r["fragmentation_variant"] != "all"
            ]
    plot(out, "practice-retrieval", plots, "Balanced candidate accuracy")
    learning_curves(out)


def learning_curves(out):
    curves = {}
    for path in sorted(out.glob("E*-practice-*/run.json")):
        run = read(path)
        require(run["complete"], f"incomplete practice checkpoint: {path.parent.name}")
        cumulative = 0
        running = []
        for update in run["history"]:
            cumulative += update["bytes"]
            running.append((cumulative, update["nats"] / update["tokens"], update["tokens"]))
        curves[path.parent.name] = running
    plot(out, "practice-learning-curves", curves, "Training nats per target token", line=True)


def compute(args, phase, out):
    budgets = []
    cap = 10_000_000_000_000
    for family in ("bpe", "wordpiece_reversible", "unigram"):
        tokenizer = args.tokenizers / family / "tokenizer.json"
        dest = out / f"compute-{family}"
        execute("phase5", corpus=args.corpus, frozen=phase / "frozen", tokenizer=tokenizer,
                family=family, output=dest, bytes=1_000_000, flops=cap)
        row = audit(dest / "run.json", args.corpus, phase / "frozen", tokenizer, dest)
        require(row["estimated_flops"] <= cap and row["device_precision"] == "bf16", "invalid GPU pilot")
        budgets.append({"family": family, **row})
    reference = read(phase / "primary/E01-s42/run.json")["estimated_flops"]
    seconds = sum(r["optimizer_seconds"] * reference / r["estimated_flops"] for r in budgets) * 9
    atomic_json(out / "compute-pilot.json", {"pilots": budgets, "reference_cap": reference,
                                            "27_run_optimizer_seconds_projection": seconds})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("phase", "audit", "corpus", "tokenizers", "benchmark", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--kind", choices=("compute", "practice", "both", "plots"), default="both")
    args = cli.parse_args()
    require(read(args.phase / "primary/queue.json")["state"] == "complete", "primary GPU queue still pending")
    require(read(args.audit / "verification.json")["complete"] == 27, "verify the full matrix first")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.kind in ("compute", "both"):
        compute(args, args.phase, args.output)
    if args.kind in ("practice", "both"):
        practice(args, args.phase, args.output,
                 (("E01-s42", "standard"), ("E04-s42", "character"), ("E07-s42", "rescaled")))
    if args.kind == "plots":
        learning_curves(args.output)
