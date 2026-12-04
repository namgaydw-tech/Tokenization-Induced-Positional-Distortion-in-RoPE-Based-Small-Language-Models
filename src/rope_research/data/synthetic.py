"""Deterministic, license-safe five-domain smoke corpus generator."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DOMAINS = ("natural", "code", "science", "logs", "math")


@dataclass(frozen=True)
class Document:
    document_id: str
    domain: str
    split: str
    source: str
    source_revision: str
    license: str
    text: str
    utf8_bytes: int
    sha256: str
    generation_seed: int


def _split(document_id: str) -> str:
    bucket = int(hashlib.sha256(document_id.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def _text(domain: str, index: int, rng: random.Random) -> str:
    ident = f"item_{index:06d}_{rng.randrange(10**8):08x}"
    if domain == "natural":
        return (
            f"Document {ident}. The careful observer compares a rare compound term, "
            f"electroencephalographically, with ordinary words. A distant marker {ident} "
            "returns after punctuation, café accents, and the Unicode symbol λ.\n"
        )
    if domain == "code":
        return (
            f"def compute_{ident}(values: list[int]) -> int:\n"
            "    total_value = 0\n"
            "    for nested_index, current_value in enumerate(values):\n"
            "        total_value += (nested_index + 1) * current_value\n"
            f"    return total_value  # {ident}\n"
        )
    if domain == "science":
        return (
            f"Experiment {ident}: the dimensionless coefficient α={rng.random():.6f} was measured "
            "under a 3.2×10⁻⁵ Pa perturbation. Character-aligned coordinates were compared with "
            f"rotary phase estimates; replicate {index} preserved the anchor {ident}.\n"
        )
    if domain == "logs":
        octet = 1 + index % 254
        return (
            f"2026-01-01T00:{index % 60:02d}:{(index * 7) % 60:02d}Z host=lab-node "
            f"event=AUTH session={ident} src=192.0.2.{octet} status=accepted\n"
            f"2026-01-01T00:{(index + 1) % 60:02d}:00Z host=lab-node event=CLOSE "
            f"session={ident} bytes={1000 + index}\n"
        )
    a, b = 2 + index % 97, 3 + (index * 5) % 89
    return (
        f"Problem {ident}: Let x_{index}={a} and y_{index}={b}. Evaluate "
        f"((x_{index}+y_{index})²-x_{index}²-y_{index}²)/2. "
        f"Answer: {a*b}. Check: 1.0e-3 × {a*b} = {(a*b)/1000:.6f}.\n"
    )


def generate_documents(target_bytes: int = 1_048_576, seed: int = 2027) -> list[Document]:
    """Generate at least target_bytes, balanced by actual UTF-8 bytes per domain."""
    if target_bytes < len(DOMAINS):
        raise ValueError("target_bytes must be at least the number of domains")
    quota = target_bytes // len(DOMAINS)
    output: list[Document] = []
    for domain_index, domain in enumerate(DOMAINS):
        rng = random.Random(seed + domain_index)
        used = 0
        index = 0
        while used < quota:
            text = _text(domain, index, rng)
            raw = text.encode("utf-8")
            document_id = f"synthetic-{domain}-{index:06d}"
            output.append(
                Document(
                    document_id=document_id,
                    domain=domain,
                    split=_split(document_id),
                    source="rope-posdist deterministic generator",
                    source_revision="v1",
                    license="MIT",
                    text=text,
                    utf8_bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    generation_seed=seed,
                )
            )
            used += len(raw)
            index += 1
    return output


def iter_training_text(documents: list[Document]) -> Iterator[str]:
    for document in sorted(documents, key=lambda item: item.document_id):
        if document.split == "train":
            yield document.text


def write_corpus(documents: list[Document], output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / "corpus.parquet"
    rows = [asdict(document) for document in documents]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, parquet_path, compression="zstd")
    raw_bytes = parquet_path.read_bytes()
    stats = {
        "schema_version": 1,
        "records": len(rows),
        "utf8_bytes": sum(row["utf8_bytes"] for row in rows),
        "parquet_bytes": len(raw_bytes),
        "parquet_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "domain_utf8_bytes": {
            domain: sum(row["utf8_bytes"] for row in rows if row["domain"] == domain)
            for domain in DOMAINS
        },
        "split_records": {
            split: sum(row["split"] == split for row in rows)
            for split in ("train", "validation", "test")
        },
        "source": "deterministic generated smoke corpus",
        "license": "MIT",
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stats

