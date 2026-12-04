"""Labelled retrieval practice with template families disjoint from v2 evaluation."""

import argparse
import hashlib
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rope_research.data.download import sha256_file
from rope_research.phase5_data import atomic_json

TEMPLATES = {
    "train": (
        "Index card [{key}] records the signature {answer}.",
        "Report the signature on card [{key}].",
    ),
    "validation": (
        "Ledger reference {key} identifies receipt {answer}.",
        "Supply the receipt identifier associated with {key}.",
    ),
}


def build(output, benchmark, count):
    if count < 1:
        raise ValueError("task count must be positive")
    rows, seen = [], set(pq.read_table(benchmark, columns=["sha256"])["sha256"].to_pylist())
    for split, (fact, query) in TEMPLATES.items():
        rng = random.Random(5120 if split == "train" else 5121)
        for index in range(count if split == "train" else max(1, count // 10)):
            variables = {"key": f"ref_{index:06d}", "answer": str(rng.randrange(1_000_000, 10_000_000))}
            distraction = ("recorded\n" if index % 2 else "d8_H4-x!\n") * (index % 18 + 1)
            prompt = fact.format(**variables) + "\n" + distraction + query.format(**variables)
            text = prompt + "\nAnswer: " + variables["answer"] + "\n"
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest in seen or hashlib.sha256(prompt.encode()).hexdigest() in seen:
                raise ValueError("duplicate or overlapping retrieval example")
            seen.add(digest)
            rows.append({
                "text": text, "domain": "synthetic", "split": split, "sha256": digest,
                "utf8_bytes": len(text.encode()), "template_family": f"phase5-practice-{split}",
            })
    output.mkdir(parents=True, exist_ok=True)
    corpus = output / "corpus.parquet"
    pq.write_table(pa.Table.from_pylist(rows), corpus, compression="zstd")
    atomic_json(output / "manifest.json", {
        "artifact": "generated retrieval practice", "parquet_sha256": sha256_file(corpus),
        "benchmark_sha256": sha256_file(benchmark), "train": count, "validation": len(rows) - count,
        "templates": {split: f"phase5-practice-{split}" for split in TEMPLATES},
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("benchmark", type=Path)
    cli.add_argument("--count", type=int, default=1000)
    args = cli.parse_args()
    build(args.output, args.benchmark, args.count)
