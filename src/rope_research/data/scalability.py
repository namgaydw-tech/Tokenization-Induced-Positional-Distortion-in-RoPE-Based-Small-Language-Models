"""Stage and verify a new 100 MB corpus without changing registered inputs."""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rope_research.data.download import sha256_file
from rope_research.data.external import DuplicateIndex, validate_corpus
from rope_research.data.integrity import normalized_fingerprint
from rope_research.data.scalability_sources import (
    code_rows,
    deepmind_rows,
    gsm_rows,
    log_rows,
    natural_rows,
    science_rows,
)
from rope_research.paths import ResearchPaths

DOMAINS = ("natural", "code", "science", "logs", "math")


def grouped_split(domain, group):
    bucket = int.from_bytes(hashlib.sha256(f"{domain}:{group}".encode()).digest()[:4], "big") % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def write_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def accept(rows, domain, target, index, seen, counts):
    for row in rows:
        raw = row["text"].encode("utf-8")
        if not 1 <= len(raw) <= 120_000:
            counts["invalid_length"] += 1
            continue
        normalized = normalized_fingerprint(row["text"])
        duplicate = "normalized_exact" if normalized in seen else (
            None if domain == "logs" else index.add(row["text"]))
        if duplicate:
            counts[duplicate] += 1
            continue
        seen.add(normalized)
        split = row.get("split", grouped_split(domain, row["group"]))
        counts["bytes"] += len(raw)
        counts[split] += 1
        yield {**row, "domain": domain, "split": split, "utf8_bytes": len(raw),
               "sha256": hashlib.sha256(raw).hexdigest()}
        if counts["bytes"] >= target:
            return


def stage(domain, config, output, cache):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    path = output / f"{domain}.parquet"
    manifest_path = output / f"{domain}.json"
    if manifest_path.exists():
        raise ValueError(f"staged evidence exists; use a new staging root for {domain}")
    provenance, errors, parts = {}, {}, {}
    rows, index, seen = [], DuplicateIndex(), set()
    target = (config[domain] * 103 + 99) // 100
    if domain == "code":
        for language, split, repo, *extra in config["repositories"]:
            grams = {"train": 64, "validation": 18, "test": 18}
            counts = Counter()
            try:
                rows.extend(accept(code_rows((language, split, repo, *extra), cache, provenance),
                                   domain, target * grams[split] // 500, index, seen, counts))
            except (KeyError, ValueError, OSError) as exc:
                errors[repo] = str(exc)
            parts[repo] = dict(counts)
            print(repo, counts["bytes"], flush=True)
    else:
        counts = Counter()
        sources = {"natural": natural_rows, "science": lambda: science_rows(provenance),
                   "logs": lambda: log_rows(cache, provenance),
                   "math": lambda: chain(gsm_rows(provenance), deepmind_rows(cache, provenance))}
        try:
            rows.extend(accept(sources[domain](), domain, target, index, seen, counts))
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            errors[domain] = str(exc)
        parts[domain] = dict(counts)
    if not rows:
        raise ValueError(f"{domain}: sources produced no usable rows: {errors}")
    temp = path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(rows), temp, compression="zstd")
    temp.replace(path)
    write_json(manifest_path, {
        "domain": domain, "bytes": sum(row["utf8_bytes"] for row in rows), "records": len(rows),
        "target": target, "sha256": sha256_file(path), "provenance": provenance,
        "parts": parts, "errors": errors, "wall_seconds": time.perf_counter() - start,
    })
    print(domain, len(rows), sum(row["utf8_bytes"] for row in rows), flush=True)


def interleave_code(rows):
    """Round robin language and split so trimming cannot drop an entire source."""
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["language"], row["split"]].append(row)
    from itertools import zip_longest

    for group in zip_longest(*by_group.values()):
        yield from (row for row in group if row is not None)


def build(staging, config, output):
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "corpus.parquet"
    if destination.exists() or (output / "manifest.json").exists():
        raise ValueError("corpus output already exists; choose a new version")
    start = time.perf_counter()
    totals, sources = {}, {}
    index, seen = DuplicateIndex(), set()
    for domain in DOMAINS:
        source = staging / f"{domain}.parquet"
        manifest = json.loads((staging / f"{domain}.json").read_text(encoding="utf-8"))
        if sha256_file(source) != manifest["sha256"]:
            raise ValueError(f"staged corpus changed: {domain}")
        sources[domain] = manifest
    temp = destination.with_suffix(".partial")
    schema = pa.schema([*(pa.field(name, pa.string()) for name in (
        "text", "source", "source_revision", "license", "group", "split", "language", "domain", "sha256")),
        pa.field("utf8_bytes", pa.int64())])
    with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
        for domain in DOMAINS:
            source = staging / f"{domain}.parquet"
            counts, languages, split_bytes = Counter(), Counter(), Counter()
            rows = (record for batch in pq.ParquetFile(source).iter_batches() for record in batch.to_pylist())
            if domain == "code":
                rows = interleave_code(rows)
            buffer = []
            for row in accept(rows, domain, config[domain], index, seen, counts):
                languages[row["language"]] += row["utf8_bytes"]
                split_bytes[row["split"]] += row["utf8_bytes"]
                buffer.append(row)
                if len(buffer) == 8192:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
                    buffer.clear()
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
            totals[domain] = {**counts, "target_bytes": config[domain], "split_bytes": dict(split_bytes),
                              "language_bytes": dict(languages), "quota_met": counts["bytes"] >= config[domain]}
    integrity = validate_corpus(temp)
    temp.replace(destination)
    write_json(output / "manifest.json", {
        "schema_version": 1, "domains": totals, "sources": sources,
        "parquet_sha256": sha256_file(destination), "parquet_bytes": destination.stat().st_size,
        "utf8_bytes": sum(row["bytes"] for row in totals.values()), "integrity": integrity,
        "approximate_deduplication": "sampled five-word shingle candidates, exact Jaccard >= 0.85",
        "log_deduplication": "normalized exact after allowlist redaction; pseudo-session grouped",
        "wall_seconds": time.perf_counter() - start,
    })


if __name__ == "__main__":
    paths = ResearchPaths.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(*DOMAINS, "build"))
    parser.add_argument("--config", type=Path, default=Path("configs/datasets/external-100.json"))
    parser.add_argument("--staging", type=Path, default=paths.datasets / "external-100-stage-v1")
    parser.add_argument("--output", type=Path, default=paths.datasets / "external-100-v1")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.action == "build":
        build(args.staging, config, args.output)
    else:
        stage(args.action, config, args.staging, paths.cache / "scalability")
