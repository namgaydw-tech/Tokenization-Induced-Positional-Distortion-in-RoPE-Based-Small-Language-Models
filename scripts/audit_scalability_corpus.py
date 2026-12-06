"""Verify corpus identity, split isolation, and redacted record structure."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from rope_research.data.download import sha256_file
from rope_research.data.integrity import normalized_fingerprint
from rope_research.data.scalability import DOMAINS, grouped_split, write_json
from rope_research.data.scalability_sources import SUFFIXES

REDACTED_LOG = re.compile(r"time=\d{6} event=(?:Receiving block|Received block|PacketResponder|Deleting block|"
                          r"Verification succeeded|BLOCK\* NameSystem\.addStoredBlock) session=([0-9a-f]{16})")
SPLITS = {"train", "validation", "test"}


def audit(corpus, benchmark, registration):
    manifest = json.loads(corpus.with_name("manifest.json").read_text(encoding="utf-8"))
    hashes = json.loads(registration.read_text(encoding="utf-8"))["sha256"]
    if sha256_file(corpus) != manifest["parquet_sha256"] or sha256_file(benchmark) != hashes["benchmark"]:
        raise ValueError("corpus or frozen benchmark hash differs")
    benchmark_keys = {normalized_fingerprint(row["text"]) for row in
                      pq.read_table(benchmark, columns=["text"]).to_pylist()}
    seen, groups, kinds = set(), {}, defaultdict(set)
    counts, sizes, normalized_benchmark_matches = Counter(), Counter(), Counter()
    for batch in pq.ParquetFile(corpus).iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            domain, split, group = row["domain"], row["split"], row["group"]
            raw = row["text"].encode("utf-8", errors="strict")
            fingerprint = normalized_fingerprint(row["text"])
            if fingerprint in seen or len(raw) != row["utf8_bytes"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("duplicate, malformed, or changed document")
            seen.add(fingerprint)
            if split not in SPLITS or groups.setdefault((domain, group), split) != split:
                raise ValueError("invalid split or group leaks across splits")
            if not all(row[key] for key in ("license", "source", "source_revision", "group")):
                raise ValueError("incomplete provenance")
            if domain == "code":
                repo = manifest["sources"]["code"]["provenance"][group]
                if (row["source_revision"], row["language"], row["license"], split) != (
                    repo["revision"], repo["language"], repo["license"], repo["split"]
                ):
                    raise ValueError("programming provenance differs from the pinned repository")
                kinds[split].add(row["language"])
            elif split != grouped_split(domain, group):
                raise ValueError("split differs from the registered group policy")
            if domain == "logs":
                match = REDACTED_LOG.fullmatch(row["text"])
                if match is None or group != f"HDFS:{match[1]}":
                    raise ValueError("unexpected raw log or invalid pseudonymous session")
            counts[domain, split] += 1
            sizes[domain, split] += len(raw)
            if fingerprint in benchmark_keys:
                normalized_benchmark_matches[domain] += 1
    if any(not counts[d, s] for d in DOMAINS for s in SPLITS):
        raise ValueError("a corpus domain lacks a held-out or training split")
    if any(kinds[s] != set(SUFFIXES) for s in SPLITS):
        raise ValueError("programming language coverage differs across splits")
    if sum(sizes.values()) != manifest["utf8_bytes"]:
        raise ValueError("corpus byte total differs from manifest")
    return {
        "corpus_sha256": manifest["parquet_sha256"], "benchmark_sha256": hashes["benchmark"],
        "normalized_benchmark_matches_by_domain": dict(normalized_benchmark_matches),
        "groups": len(groups), "records": len(seen), "utf8_bytes": sum(sizes.values()),
        "domains": {d: {s: {"records": counts[d, s], "bytes": sizes[d, s]} for s in sorted(SPLITS)}
                    for d in DOMAINS},
        "programming_languages_per_split": {s: sorted(kinds[s]) for s in sorted(SPLITS)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--registration", type=Path, default=Path("manifests/phase7/replication-registration.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, audit(args.corpus, args.benchmark, args.registration))
