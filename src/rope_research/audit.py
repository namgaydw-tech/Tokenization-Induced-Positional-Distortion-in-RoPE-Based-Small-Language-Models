"""Coverage and positional sensitivity analysis with machine-readable plot inputs."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from rope_research.alignment.spans import intersecting_token_indices, quartile_anchor_pair
from rope_research.benchmark import derive
from rope_research.data.download import sha256_file
from rope_research.mathematics.distortion import rope_frequencies
from rope_research.tokenization.prefix import PrefixCodec
from rope_research.tokenization.train import REVERSIBLE_PREFIX, train_tokenizer

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def anchors(text):
    if len(text) < 2:
        return
    yield "quartile", *quartile_anchor_pair(text)
    words = list(re.finditer(r"\w+", text))
    if len(words) >= 2:
        yield "word", words[len(words) // 4].span(), words[3 * len(words) // 4].span()


def draw(output, name, groups, ylabel, line=False, formats=("svg", "png"), *, xlabel=None):
    categories = {point[0] for points in groups.values() for point in points if isinstance(point[0], str)}
    legend_rows = (len(groups) + 2) // 3 if len(groups) > 1 else 0
    width = max(8, min(18, 0.42 * len(categories) + 2))
    height = 4 + min(4, 0.30 * legend_rows)
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["series", "x", "value", "count"])
        for series, points in sorted(groups.items()):
            x, y, counts = zip(*points)
            writer.writerows(zip([series] * len(x), x, y, counts))
            if line:
                ax.plot(x, y, marker=".", label=series)
            elif len(groups) == 1:
                ax.bar(x, y)
            else:
                ax.plot(x, y, marker="o", linestyle="none", label=series)
    ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    if len(categories) > 7 or any(len(label) > 16 for label in categories):
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    if len(groups) > 1:
        legend_location = "lower center" if xlabel else "upper center"
        ax.legend(loc=legend_location, bbox_to_anchor=(0.5, 1.02), ncol=min(3, len(groups)), fontsize=8)
    for suffix in formats:
        fig.savefig(output / f"{name}.{suffix}", dpi=300)
    plt.close(fig)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(args.corpus).to_pylist()
    train = [r["text"] for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] != "train"]
    families = ("bpe", "wordpiece", "unigram")
    tok = {
        f: (Tokenizer.from_file(str(args.tokenizers / f / "tokenizer.json")) if args.tokenizers
            else train_tokenizer(f, train, args.vocab, args.output / "tokenizers" / f))
        for f in families
    }
    chars, nbytes = sum(map(len, train)), sum(len(t.encode()) for t in train)
    counts = {f: sum(len(e.ids) for e in tok[f].encode_batch(train)) for f in families}
    shared = 3 * chars / sum(counts.values()), 3 * nbytes / sum(counts.values())
    freqs = rope_frequencies(64)
    coverage, positional = [], []
    fitted = {}
    reversible = None if args.tokenizers else train_tokenizer(
        "wordpiece_reversible", train, args.vocab, args.output / "tokenizers" / "wordpiece_reversible"
    )
    reversible_coverage = {}
    if reversible is not None:
        codec = PrefixCodec(reversible, continuation=REVERSIBLE_PREFIX)
        reversible_coverage = {
            row["sha256"]: codec.reconstructs(enc.ids, row["text"])
            for row, enc in zip(held, reversible.encode_batch([r["text"] for r in held]))
        }
    for f in families:
        tokenizer = tok[f]
        native = PrefixCodec(tokenizer)
        adapted = PrefixCodec(tokenizer, strip_wordpiece=f == "wordpiece")
        used = set()
        encoded = tokenizer.encode_batch([r["text"] for r in held])
        for row, enc in zip(held, encoded):
            text = row["text"]
            used.update(enc.ids)
            sample_id = row["sha256"]
            coverage.append({
                "id": sample_id, "domain": row["domain"], "split": row["split"], "tokenizer": f,
                "native": tokenizer.decode(enc.ids, False) == text and native.unknown not in enc.ids,
                "adapted": adapted.reconstructs(enc.ids, text),
                "unknown": enc.ids.count(native.unknown), "tokens": len(enc.ids),
                "words": len(text.split()), "bytes": len(text.encode()),
                "prefix_matches_offsets": adapted.positions(enc.ids) == [a for a, _ in enc.offsets],
            })
            for policy, a, b in anchors(text):
                first = intersecting_token_indices(enc.offsets, *a)
                second = intersecting_token_indices(enc.offsets, *b)
                cd, bd = b[0] - a[0], len(text[a[0]:b[0]].encode())
                td = second[0] - first[0] if first and second else None
                for ref, distance, scale in (
                    ("character_shared", cd, shared[0]), ("byte_shared", bd, shared[1]),
                    ("character_specific", cd, chars / counts[f]),
                    ("byte_specific", bd, nbytes / counts[f]),
                ):
                    delta = None if td is None else td - distance / scale
                    positional.append({
                        "id": sample_id, "domain": row["domain"], "tokenizer": f, "policy": policy,
                        "reference": ref, "scale": scale, "character_distance": cd, "byte_distance": bd,
                        "token_distance": td, "anchor_tokens": len(first), "signed": delta,
                        "relative": None if delta is None else abs(delta) / (distance / scale),
                        "phase": None if delta is None else (1 - np.cos(delta * freqs)).tolist(),
                    })
        fitted[f] = {"vocab": tokenizer.get_vocab_size(), "used": len(used), "train_tokens": counts[f]}
    for name, table in (("coverage", coverage), ("positions", positional)):
        pq.write_table(pa.Table.from_pylist(table), args.output / f"{name}.parquet", compression="zstd")
    metadata = {"corpus_sha256": sha256_file(args.corpus), "shared_scales": shared, "tokenizers": fitted}
    for kind in ("native", "adapted", "reversible"):
        if kind == "reversible" and reversible is None:
            continue
        success = defaultdict(int)
        for row in coverage:
            field = "native" if kind == "reversible" else kind
            good = row[field]
            if kind == "reversible" and row["tokenizer"] == "wordpiece":
                good = reversible_coverage[row["id"]]
            success[row["id"]] += good
        subset = sorted(k for k, n in success.items() if n == len(families))
        (args.output / f"common-{kind}.json").write_text(json.dumps(subset), encoding="utf-8")
        metadata[f"common_{kind}"] = len(subset)
    metadata["held_out"] = len(held)
    if reversible is not None:
        metadata["reversible_wordpiece"] = {
            "vocab": reversible.get_vocab_size(), "successful": sum(reversible_coverage.values()),
        }
    groups = defaultdict(list)
    for row in coverage:
        groups[row["tokenizer"], row["domain"]].append(row)
    for name, getter, label in (
        ("reconstruction", lambda g: np.mean([r["native"] for r in g]), "Exact reconstruction fraction"),
        ("fragmentation", lambda g: np.mean([r["tokens"] / max(1, r["words"]) for r in g]), "Mean tokens per whitespace unit"),
    ):
        plot = defaultdict(list)
        for (f, d), group in sorted(groups.items()):
            plot[f].append((d, getter(group), len(group)))
        draw(args.output, name, plot, label)
    quantiles = {}
    for (family, domain), group in sorted(groups.items()):
        ratios = sorted(row["tokens"] / max(row["words"], 1) for row in group)
        quantiles[f"{family} / {domain}"] = [
            (percentile, float(np.percentile(ratios, percentile)), len(ratios))
            for percentile in range(0, 101, 10)
        ]
    draw(args.output, "fragmentation-distribution", quantiles, "Tokens per whitespace unit", line=True)
    by_domain = defaultdict(int)
    for row in rows:
        by_domain[row["domain"]] += row["utf8_bytes"]
    draw(args.output, "corpus", {"corpus": [(d, v, 1) for d, v in sorted(by_domain.items())]}, "UTF-8 bytes")
    draw(args.output, "vocabulary", {"vocab": [(f, r["used"] / r["vocab"], r["vocab"])
         for f, r in fitted.items()]}, "Vocabulary utilization")
    for name, key in (("distance", "character_distance"), ("discrepancy", "domain"),
                      ("anchor-fragmentation", "anchor_tokens"), ("frequency", None)):
        bins = defaultdict(list)
        for row in positional:
            if row["policy"] != "quartile" or row["phase"] is None:
                continue
            series = f"{row['tokenizer']} {row['reference']}"
            if key is None:
                for i, phase in enumerate(row["phase"]):
                    bins[series, i].append(phase)
            else:
                x = row[key]
                if key == "character_distance":
                    x = 2 ** int(x).bit_length() // 2
                bins[series, x].append(abs(row["signed"]))
        plot = defaultdict(list)
        for (series, x), values in sorted(bins.items()):
            plot[series].append((x, np.mean(values), len(values)))
        draw(args.output, name, plot, "Mean phase discrepancy" if key is None else "Mean absolute discrepancy",
             line=key != "domain")
    if args.benchmark:
        raw = pq.read_table(args.benchmark).to_pylist()
        for f in families:
            pq.write_table(pa.Table.from_pylist(list(derive(raw, tok[f], f, shared[0]))),
                           args.output / f"benchmark-{f}.parquet", compression="zstd")
    (args.output / "audit.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("corpus", "output", "tokenizers", "benchmark"):
        parser.add_argument(f"--{name}", type=Path, required=name in {"corpus", "output"})
    parser.add_argument("--vocab", type=int, default=8192)
    run(parser.parse_args())
