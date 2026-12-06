"""Verify frozen Phase I and II inputs without downloading or changing data."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from rope_research.data.download import sha256_file
from rope_research.data.external import validate_corpus
from rope_research.data.integrity import normalized_fingerprint
from rope_research.paths import ResearchPaths
from rope_research.tokenization.sweep import FAMILIES
from rope_research.tokenization.train import train_tokenizer


def repeatability(corpus, target):
    train = pq.read_table(corpus, columns=["text"], filters=[("split", "=", "train")])["text"].to_pylist()
    held = pq.read_table(corpus, columns=["text"], filters=[("split", "=", "validation")])["text"].to_pylist()
    rows = []
    for family in FAMILIES:
        folders = [target / repeat / family for repeat in ("a", "b")]
        first, second = [train_tokenizer(family, train, 1024, folder) for folder in folders]
        sha_a, sha_b = (sha256_file(folder / "tokenizer.json") for folder in folders)
        pairs = list(zip(first.encode_batch(held), second.encode_batch(held), strict=True))
        rows.append({
            "family": family, "requested_vocab": 1024, "first_sha256": sha_a, "second_sha256": sha_b,
            "identical_serialization": sha_a == sha_b, "validation_documents": len(held),
            "same_segmentation_and_offsets": sum(a.tokens == b.tokens and a.offsets == b.offsets for a, b in pairs),
            "same_ids": sum(a.ids == b.ids for a, b in pairs),
        })
    return rows


def audit(paths, frozen, benchmark_manifest, smoke, reference_smoke):
    corpus = paths.datasets / "external-010-final/corpus.parquet"
    expected = json.loads(frozen.read_text(encoding="utf-8"))["parquet_sha256"]
    if sha256_file(corpus) != expected:
        raise ValueError("external corpus SHA-256 differs from the frozen manifest")
    groups = defaultdict(set)
    domains, splits = Counter(), Counter()
    licenses = defaultdict(set)
    for row in pq.read_table(corpus).to_pylist():
        groups[normalized_fingerprint(row["text"])].add(row["split"])
        domains[row["domain"]] += row["utf8_bytes"]
        splits[row["split"]] += row["utf8_bytes"]
        licenses[row["domain"]].add(row["license"])

    benchmark = paths.datasets / "posdist-006-v2/raw.parquet"
    benchmark_hash = sha256_file(benchmark)
    registered = json.loads(benchmark_manifest.read_text(encoding="utf-8"))["sha256"]["benchmark"]
    if benchmark_hash != registered:
        raise ValueError("benchmark SHA-256 differs from the registered snapshot")
    table = pq.read_table(benchmark, columns=["sample_id", "domain", "text"])
    if len(set(table["sample_id"].to_pylist())) != table.num_rows:
        raise ValueError("duplicate sample ID in benchmark")
    prompts = table["text"].to_pylist()
    snapshot = {
        "records": table.num_rows, "domains": dict(sorted(Counter(table["domain"].to_pylist()).items())),
        "sha256": benchmark_hash, "utf8_prompt_bytes": sum(len(text.encode("utf-8")) for text in prompts),
        "normalized_exact_matches_to_corpus": sum(normalized_fingerprint(text) in groups for text in prompts),
    }
    current = pq.ParquetFile(smoke).metadata
    original = pq.ParquetFile(reference_smoke).metadata
    smoke_audit = {
        "records": current.num_rows, "artifact_sha256": sha256_file(smoke),
        "original_sha256": sha256_file(reference_smoke),
        "original_writer": original.created_by, "current_writer": current.created_by,
        "logical_table_equal": pq.read_table(smoke).equals(pq.read_table(reference_smoke)),
    }
    return {
        "corpus_sha256": expected, "parquet_bytes": corpus.stat().st_size,
        "domain_bytes": dict(sorted(domains.items())), "split_bytes": dict(sorted(splits.items())),
        "license_labels": {key: sorted(value) for key, value in sorted(licenses.items())},
        "integrity": validate_corpus(corpus),
        "normalized_cross_split_groups": sum(len(group) > 1 for group in groups.values()),
        "benchmark": snapshot, "smoke": smoke_audit,
    }


if __name__ == "__main__":
    paths = ResearchPaths.from_environment()
    target = paths.experiments / "foundation-validation"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=Path("manifests/phase234-external-corpus.json"))
    parser.add_argument("--benchmark-manifest", type=Path, default=Path("manifests/phase7/replication-registration.json"))
    parser.add_argument("--smoke", type=Path, default=target / "smoke/dataset/corpus.parquet")
    parser.add_argument("--reference-smoke", type=Path, default=paths.experiments / "smoke-001/dataset/corpus.parquet")
    parser.add_argument("--output", type=Path, default=target / "corpus-audit.json")
    parser.add_argument("--repeatability", type=Path, help="directory for two separate smoke tokenizer fits")
    args = parser.parse_args()
    report = audit(paths, args.frozen, args.benchmark_manifest, args.smoke, args.reference_smoke)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    if args.repeatability:
        rows = repeatability(args.smoke, args.repeatability)
        output = args.repeatability / "verification.json"
        output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(output)
