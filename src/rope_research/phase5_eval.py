"""Frozen likelihood and retrieval evaluation of completed Phase V checkpoints."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from rope_research.data.download import sha256_file
from rope_research.model import Decoder, ModelConfig
from rope_research.phase5 import batches, evaluate, losses
from rope_research.phase5_data import (
    FAMILIES,
    Window,
    atomic_json,
    encode_rows,
    exact,
    load_codec,
    load_frozen,
    token_path,
)

ANSWER_TOKENS = 12


def candidates(rows):
    by_style = defaultdict(list)
    for row in rows:
        by_style[row["domain"]].append(row)
    for style in by_style.values():
        answers = list(dict.fromkeys(row["answer"] for row in style))
        for row in style:
            index = answers.index(row["answer"])
            yield row, [answers[(index + d) % len(answers)] for d in (0, 17, 43, 91)]


def prepare(row, choices, tok, codec, context):
    prompt = row["text"] + "\nAnswer:"
    prefix = tok.encode(prompt, add_special_tokens=False).ids
    if not exact(codec, prefix, prompt) or len(prefix) + 1 + ANSWER_TOKENS > context:
        return None
    bos = tok.token_to_id("[BOS]")
    output = []
    for answer in choices:
        combined = prompt + " " + answer + "\n"
        ids = tok.encode(combined, add_special_tokens=False).ids
        if (not exact(codec, ids, combined) or ids[:len(prefix)] != prefix
                or len(ids) - len(prefix) > ANSWER_TOKENS):
            return None
        start = len(prefix)
        inputs = [bos, *ids[:-1]]
        output.append(Window(
            inputs, codec.positions(inputs), [-100] * start + ids[start:],
            row["domain"], 0, start, False,
        ))
    return [bos, *prefix], output


def freeze_fit(bench, tokenizers, context):
    readers = {f: load_codec(token_path(tokenizers, f), f) for f in FAMILIES}
    rows = pq.read_table(bench).to_pylist()
    fit = defaultdict(list)
    coverage = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row, answers in candidates(rows):
        for f, (tok, codec) in readers.items():
            if prepare(row, answers, tok, codec, context) is not None:
                fit[f].append(row["sample_id"])
                coverage[row["domain"]][f][0] += 1
            coverage[row["domain"]][f][1] += 1
    common = sorted(set.intersection(*(set(fit[f]) for f in FAMILIES)))
    return {
        "context": context, "answer_budget": ANSWER_TOKENS, "common": common, "fit": fit,
        "coverage": coverage, "bench_sha256": sha256_file(bench),
        "tokenizers_sha256": {f: sha256_file(token_path(tokenizers, f)) for f in FAMILIES},
    }


@torch.inference_mode()
def greedy_batch(model, prefixes, codec, device, eos):
    ids = [list(prefix) for prefix in prefixes]
    prefix_length = len(ids[0])
    seen = None
    for _ in range(ANSWER_TOKENS):
        inputs = ids if seen is None else [row[-1:] for row in ids]
        coords = None
        if model.config.mode == "character":
            coords = torch.tensor([codec.positions(row)[-len(inputs[0]):] for row in ids], device=device)
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.bfloat16):
            logits, seen = model(torch.tensor(inputs, device=device), starts=coords, cache=seen, use_cache=True)
        for row, token in zip(ids, logits[:, -1].argmax(-1).tolist()):
            row.append(token)
    result = []
    for row in ids:
        suffix = row[prefix_length:]
        if eos in suffix:
            suffix = suffix[:suffix.index(eos)]
        prediction = codec.decode(suffix).split("\n", 1)[0].strip()
        result.append(prediction)
    return result


@torch.inference_mode()
def retrieval(model, bench, fit, family, tok, codec, device):
    raw = pq.read_table(bench).to_pylist()
    eligible, common = set(fit["fit"][family]), set(fit["common"])
    pad, eos = (tok.token_to_id(name) for name in ("[PAD]", "[EOS]"))
    prepared = []
    groups = defaultdict(list)
    for row, choices in candidates(raw):
        if row["sample_id"] in eligible:
            value = prepare(row, choices, tok, codec, fit["context"])
            if value is None:
                raise ValueError("frozen fit row became ineligible")
            prefix, windows = value
            groups[len(prefix)].append((row, choices, prefix, windows))
    for size, entries in sorted(groups.items()):
        for group in batches(entries, 16):
            guesses = greedy_batch(model, [entry[2] for entry in group], codec, device, eos)
            flat = [window for entry in group for window in entry[3]]
            scores = []
            for batch in batches(flat, 16):
                scores.extend(losses(model, batch, pad, device, device.type == "cuda").sum(-1).tolist())
            for i, ((row, choices, _, _), prediction) in enumerate(zip(group, guesses)):
                nats = scores[4 * i:4 * i + 4]
                answer = row["answer"]
                prepared.append({
                    "sample_id": row["sample_id"], "pair_id": row["pair_id"],
                    "template_family": row["template_family"], "domain": row["domain"],
                    "variant": row["variant"], "prompt_tokens": size, "raw_chars": row["characters"],
                    "anchor_distance": row["character_distance"], "common_fit": row["sample_id"] in common,
                    "tokens_per_char": (size - 1) / (row["characters"] + len("\nAnswer:")),
                    "answer_nats": nats[0], "candidate_nats": nats, "answer": answer,
                    "candidate_correct": nats[0] < min(nats[1:]),
                    "prediction": prediction, "exact_match": prediction == answer,
                    "answer_span_correct": bool(re.search(
                        r"(?<!\w)" + re.escape(answer) + r"(?!\w)", prediction,
                    )),
                })
    return prepared


def run(args):
    import json

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    identity = state["identity"]
    if (len(state["history"]) != identity["planned_steps"]
            or sha256_file(args.tokenizer) != identity["tokenizer_sha256"]
            or sha256_file(args.corpus) != identity["corpus_sha256"]):
        raise ValueError("evaluation requires a complete checkpoint and matching inputs")
    fit = json.loads(args.fit.read_text(encoding="utf-8"))
    family = identity["family"]
    if (fit["context"] != identity["model"]["context"] or fit["bench_sha256"] != sha256_file(args.benchmark)
            or fit["tokenizers_sha256"][family] != identity["tokenizer_sha256"]):
        raise ValueError("benchmark context or content differs from the freeze")
    device = torch.device(args.device)
    tok, codec = load_codec(args.tokenizer, family)
    model = Decoder(ModelConfig(**identity["model"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    score = None
    if not args.retrieval_only:
        rows = load_frozen(args.corpus, args.frozen, args.tokenizer, family, "test")
        score = evaluate(model, encode_rows(rows, tok, codec, fit["context"]), tok.token_to_id("[PAD]"),
                         device, args.device == "cuda", 8)
    results = retrieval(model, args.benchmark, fit, family, tok, codec, device)
    path = args.output / "retrieval.parquet"
    pq.write_table(pa.Table.from_pylist(results), path, compression="zstd")
    summary = {}
    for label, group in (("full_fit", results), ("common_fit", [r for r in results if r["common_fit"]])):
        summary[label] = {
            "count": len(group), **{m: sum(r[m] for r in group) / len(group) for m in (
                "exact_match", "candidate_correct", "answer_span_correct",
            )},
        }
    atomic_json(args.output / "evaluation.json", {
        "identity": identity, "checkpoint_sha256": sha256_file(args.checkpoint),
        "test_subset_sha256": sha256_file(args.frozen / "test.json") if score else None,
        "fit_sha256": sha256_file(args.fit),
        "retrieval_sha256": sha256_file(path), "test": score, "retrieval": summary,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("checkpoint", "corpus", "tokenizer", "frozen", "benchmark", "fit", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument("--retrieval-only", action="store_true")
    run(cli.parse_args())
