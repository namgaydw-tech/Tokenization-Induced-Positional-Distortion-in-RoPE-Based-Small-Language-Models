"""Isolated log follow-up using the approved, redacted Loghub artifact."""

import argparse
import difflib
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import fmean

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tokenizers import pre_tokenizers

from rope_research.alignment.spans import intersecting_token_indices
from rope_research.data.download import sha256_file
from rope_research.model import Decoder, ModelConfig
from rope_research.phase5 import evaluate
from rope_research.phase5_analysis import plot
from rope_research.phase5_data import atomic_json, encode_rows, exact, load_codec, load_frozen
from rope_research.phase6_audit import csv_table, read, require
from rope_research.tokenization.train import build_tokenizer

HOLDOUT = {"Verification succeeded": "validation", "Deleting block": "test"}
RECORD = re.compile(r"(?:([A-Z][a-z]{2}\s+\d+ \d\d:\d\d:\d\d) )?event=(.+) (session|process)=([0-9a-f]{16})")


def template(text):
    record = RECORD.fullmatch(text)
    if record is None:
        raise ValueError("unexpected non-allowlisted log shape")
    return record


def split_logs(rows):
    sessions = defaultdict(list)
    cross = []
    for r in rows:
        t = template(r["text"])
        if r["group"] == "HDFS":
            sessions[t[4]].append(r)
        else:
            cross.append({**r, "split": f"cross_{r['group'].lower()}"})
    output, removed = list(cross), 0
    for group in sessions.values():
        splits = {HOLDOUT.get(template(r["text"])[2], "train") for r in group}
        if len(splits) != 1:
            removed += len(group)
            continue
        split = splits.pop()
        output.extend({**r, "split": split} for r in group)
    templates = defaultdict(set)
    for r in output:
        templates[r["split"]].add(template(r["text"])[2].lower().removesuffix(" block"))
    for left, right in combinations(templates.values(), 2):
        # The generic HDFS object name carries no event-template identity.
        require(all(max(difflib.SequenceMatcher(None, x, y).ratio(),
                        difflib.SequenceMatcher(None, y, x).ratio()) < 0.75
                    for x in left for y in right), "near log template overlap across splits")
    require(len({r["sha256"] for r in output}) == len(output), "duplicate texts in log artifact")
    return output, removed, dict(templates)


def prepare(source, output):
    rows = pq.read_table(source, filters=[("domain", "=", "logs")]).to_pylist()
    data, removed, templates = split_logs(rows)
    output.mkdir(parents=True, exist_ok=True)
    corpus, tok_path = output / "corpus.parquet", output / "tokenizer.json"
    pq.write_table(pa.Table.from_pylist(data), corpus, compression="zstd")
    tokenizer, trainer = build_tokenizer("bpe")
    trainer.vocab_size = 8192
    trainer.initial_alphabet = pre_tokenizers.ByteLevel.alphabet()
    tokenizer.train_from_iterator((r["text"] for r in data if r["split"] == "train"), trainer=trainer)
    require(tokenizer.get_vocab_size() == 8192, "log vocabulary failed size control")
    tokenizer.save(str(tok_path))
    _, codec = load_codec(tok_path, "bpe")
    artifacts = {"corpus_sha256": sha256_file(corpus), "tokenizers_sha256": {"bpe": sha256_file(tok_path)}}
    frozen = output / "frozen"
    frozen.mkdir(exist_ok=True)
    density = defaultdict(list)
    train = [r for r in data if r["split"] == "train"]
    scale = sum(len(r["text"]) for r in train) / sum(len(tokenizer.encode(r["text"]).ids) for r in train)
    split_counts = Counter(r["split"] for r in data)
    for split in split_counts:
        records = [r for r in data if r["split"] == split]
        eligible = []
        for r in records:
            enc = tokenizer.encode(r["text"], add_special_tokens=False)
            if not exact(codec, enc.ids, r["text"]):
                continue
            eligible.append(r)
            row = template(r["text"])
            id_tokens = intersecting_token_indices(enc.offsets, *row.span(4))
            timestamp_tokens = intersecting_token_indices(enc.offsets, *row.span(1)) if row[1] else []
            a = intersecting_token_indices(enc.offsets, row.start(2), row.start(2) + 1)
            dc = row.start(4) - row.start(2)
            require(a and id_tokens, "log anchors unexpectedly unaligned")
            residual = id_tokens[0] - a[0] - dc / scale
            density[split].append((len(enc.ids), len(enc.ids) / len(r["text"]), len(id_tokens),
                                   len(timestamp_tokens) if row[1] else None, residual))
        atomic_json(frozen / f"{split}.json", {
            **artifacts, "split": split, "eligible": [r["sha256"] for r in eligible],
            "coverage": {"logs": {"total": len(records), "common": len(eligible),
                                 "scored_bytes": sum(r["utf8_bytes"] for r in eligible)}},
        })
    field_rows = []
    for split, values in density.items():
        timestamps = [r[3] for r in values if r[3] is not None]
        durations = [r[0] for r in values]
        field_rows.append({
            "split": split, "records": len(values), "mean_tokens": fmean(durations),
            "min_tokens": min(durations), "max_tokens": max(durations),
            "mean_tokens_per_character": fmean(r[1] for r in values),
            "mean_id_tokens": fmean(r[2] for r in values),
            "mean_timestamp_tokens": fmean(timestamps) if timestamps else None,
            "mean_absolute_residual": fmean(abs(r[4]) for r in values),
        })
    csv_table(output / "field-fragmentation.csv", field_rows)
    atomic_json(output / "dataset.json", {
        **artifacts, "source_sha256": sha256_file(source), "source": "redacted Loghub artifacts",
        "license": "Loghub research terms; retain local and do not redistribute raw events in this release",
        "template_groups": {k: sorted(v) for k, v in templates.items()}, "purged_rows": removed,
        "counts": dict(split_counts), "scale": scale, "ip_addresses_retained": False,
        "interpretation": "HDFS within-system splits are event-template-held-out and session-disjoint. "
                          "Log-only training plus template shift differs from the primary five-domain study.",
    })


def score(output, checkpoints):
    tok_path, corpus = output / "tokenizer.json", output / "corpus.parquet"
    tok, codec = load_codec(tok_path, "bpe")
    pad = tok.token_to_id("[PAD]")
    device = torch.device("cuda")
    measures = []
    training_identity = set()
    modes = set()
    for path in checkpoints:
        run = read(path.parent / "run.json")
        state = torch.load(path, weights_only=True, map_location="cpu")
        require(sha256_file(path) == run["checkpoint_sha256"] and run["complete"]
                and state["identity"] == run["identity"], "invalid log checkpoint")
        identity = run["identity"]
        training_identity.add((run["bytes"], identity["order_sha256"], identity["seed"],
                               identity["corpus_sha256"], identity["tokenizer_sha256"]))
        modes.add(identity["model"]["mode"])
        model = Decoder(ModelConfig(**state["identity"]["model"])).to(device)
        model.load_state_dict(state["model"])
        for split in ("validation", "test", "cross_linux", "cross_openssh"):
            rows = load_frozen(corpus, output / "frozen", tok_path, "bpe", split)
            result = evaluate(model, encode_rows(rows, tok, codec, 256), pad, device, True, 8)["all"]
            measures.append({"run": path.parent.name, "mode": state["identity"]["model"]["mode"],
                             "seed": state["identity"]["seed"], "split": split, "records": len(rows),
                             "bytes": result["bytes"], "bpb": result["bpb"],
                             "checkpoint_sha256": run["checkpoint_sha256"], "finite": math.isfinite(result["bpb"])})
    require(len(checkpoints) == 3 and modes == {"standard", "character", "rescaled"}
            and len(training_identity) == 1, "log replication training identities differ")
    csv_table(output / "log-sensitivity.csv", measures)
    plot(output, "log-system-bpb", {
        mode: [(r["split"], r["bpb"], r["records"]) for r in measures if r["mode"] == mode]
        for mode in ("standard", "character", "rescaled")
    }, "Held-out log BPB")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--checkpoints", type=Path, nargs="+")
    args = cli.parse_args()
    if args.source:
        prepare(args.source, args.output)
    if args.checkpoints:
        score(args.output, args.checkpoints)
