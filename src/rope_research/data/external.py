"""Opt-in bounded pilot ingestion. Incomplete domains remain explicitly visible."""

import argparse
import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rope_research.data.download import sha256_file
from rope_research.data.integrity import normalized_fingerprint

QUOTAS = {
    "natural": 3_000_000, "code": 2_500_000, "science": 2_000_000,
    "logs": 1_500_000, "math": 1_000_000,
}
SCALE_MULTIPLIERS = {"pilot": 1, "primary": 10, "extended": 25, "scalability": 50}
FINEWEB = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
GSM = "3101c7d5072418e28b9008a6636bde82a006892c"
LOGHUB = "dd61d0952749ee7963bde24220d1be5ede023033"
HDFS_ARCHIVE = "https://zenodo.org/records/8196385/files/HDFS_v1.zip"
CODE = (
    ("numpy/numpy", "f14ff1a5b61f361633abe7e708e28dd055837b70", "numpy/", "BSD-3-Clause"),
    ("pandas-dev/pandas", "4e25e60b8bf6b16f6c871a757c8b6d55f54f8629", "pandas/", "BSD-3-Clause"),
    ("python/cpython", "a92a4d1e5aa7656f7a808f97c7ca4f082fbae319", "Lib/", "PSF-2.0"),
)
CODE_SPLITS = dict(zip((repo for repo, *_ in CODE), ("train", "validation", "test")))
LOG_SPLITS = {"HDFS": "train", "Linux": "validation", "OpenSSH": "test"}


def fetch(url, cap=8_000_000):
    with urllib.request.urlopen(url, timeout=25) as response:
        data = response.read(cap + 1)
    if len(data) > cap:
        raise ValueError(f"response exceeds {cap} bytes: {url}")
    return data


def raw_url(repo, revision, path):
    return f"https://raw.githubusercontent.com/{repo}/{revision}/{urllib.parse.quote(path)}"


def hdfs_rows(stream, url, revision):
    templates = ("Receiving block", "Received block", "PacketResponder", "Deleting block",
                 "Verification succeeded", "BLOCK* NameSystem.addStoredBlock")
    for i, line in enumerate(stream):
        if i >= 200_000:
            break
        for template in templates:
            if template in line and (block := re.search(r"\bblk_-?\d+\b", line)):
                alias = hashlib.sha256(block[0].encode()).hexdigest()[:16]
                text = f"event={template} session={alias}"
                yield text, f"{url}#L{i + 1}", revision, "Loghub research terms", "HDFS"
                break


def log_holdouts():
    systems = {
        "Linux": ("session opened", "session closed", "authentication failure"),
        "OpenSSH": ("connection closed", "received disconnect", "connection reset"),
    }
    for system, templates in systems.items():
        url = raw_url("logpai/loghub", LOGHUB, f"{system}/{system}_2k.log")
        try:
            lines = fetch(url).decode().splitlines()
        except (OSError, UnicodeError) as exc:
            print(f"Skipped unavailable log holdout {system}: {exc}", flush=True)
            continue
        for i, line in enumerate(lines):
            stamp = re.match(r"^[A-Z][a-z]{2} +\d{1,2} \d\d:\d\d:\d\d", line)
            pid = re.search(r"\[(\d{1,8})\]", line)
            event = next((t for t in templates if t in line.casefold()), None)
            if stamp and pid and event:
                alias = hashlib.sha256(f"{system}:{pid[1]}".encode()).hexdigest()[:16]
                text = f"{stamp[0]} event={event} process={alias}"
                yield text, f"{url}#L{i + 1}", LOGHUB, "Loghub research terms", system


def source_rows(domain, quota, *, archive_logs=False):
    if domain == "natural":
        from datasets import load_dataset

        repo = "HuggingFaceFW/fineweb-edu"
        for i, row in enumerate(load_dataset(
            repo, "sample-10BT", revision=FINEWEB, split="train", streaming=True,
        )):
            yield row["text"], f"{repo}:{row.get('id', i)}", FINEWEB, "ODC-By-1.0", row["url"]
    elif domain == "math":
        url = raw_url("openai/grade-school-math", GSM, "grade_school_math/data/train.jsonl")
        for i, line in enumerate(fetch(url).decode().splitlines()):
            row = json.loads(line)
            text = row["question"] + "\n" + row["answer"]
            yield text, f"{url}#L{i + 1}", GSM, "MIT", family(row["question"])
    elif domain == "code":
        for repo, revision, prefix, license_id in CODE:
            try:
                tree = json.loads(fetch(f"https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1"))
            except OSError as exc:
                print(f"Skipped unavailable code repository {repo} at {revision}: {exc}", flush=True)
                continue
            candidates = sorted(
                (-row["size"], row["path"]) for row in tree["tree"]
                if row["path"].startswith(prefix) and row["path"].endswith(".py")
                and row.get("size", 0) in range(1024, 100_001)
                and not any(s in row["path"] for s in ("test", "vendor", "extern"))
            )
            urls = [raw_url(repo, revision, path) for _, path in candidates]
            used = 0
            def fetch_code(url):
                try:
                    return fetch(url, cap=101_000).decode()
                except (OSError, UnicodeError):
                    return None

            with ThreadPoolExecutor(max_workers=8) as pool:
                for start in range(0, len(urls), 8):
                    batch = urls[start:start + 8]
                    for url, text in zip(batch, pool.map(fetch_code, batch)):
                        if used >= quota // len(CODE) + 50_000:
                            break
                        if text is None:
                            continue
                        used += len(text.encode())
                        yield text, url, revision, license_id, repo
                    if used >= quota // len(CODE) + 50_000:
                        break
    elif domain == "science":
        for start in range(0, 20_000, 100):
            query = urllib.parse.urlencode({
                "q": 'doc_type:full AND (subject:"Optics" OR subject:"Physics" OR subject:"Signal processing")'
                     " AND publication_date:[2020-01-01T00:00:00Z TO 2023-12-31T23:59:59Z]",
                "fl": "id,title,abstract,publication_date", "rows": 100, "start": start,
                "sort": "id asc", "wt": "json",
            })
            page = json.loads(fetch("https://api.plos.org/search?" + query))["response"]["docs"]
            if not page:
                break
            for row in page:
                doi = row["id"]
                abstract = row.get("abstract", [])
                if not re.fullmatch(r"10\.1371/journal\.\w+\.\d+", doi) or not abstract:
                    continue
                if isinstance(abstract, str):
                    abstract = [abstract]
                text = row["title"] + "\n" + "\n".join(abstract)
                revision = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
                yield text, "https://doi.org/" + doi, revision, "PLOS CC BY terms", doi
    elif domain == "logs":
        url = raw_url("logpai/loghub", LOGHUB, "HDFS/HDFS_2k.log")
        # Keep only fixed event phrases and use redacted fields; raw payloads are discarded.
        yield from hdfs_rows(fetch(url).decode().splitlines(), url, LOGHUB)
        if archive_logs:
            import fsspec

            with (
                fsspec.open(HDFS_ARCHIVE, "rb", block_size=2**20) as remote,
                zipfile.ZipFile(remote) as archive,
            ):
                member = next(name for name in archive.namelist() if name.rsplit("/", 1)[-1] == "HDFS.log")
                with archive.open(member) as stream, io.TextIOWrapper(stream, encoding="utf-8") as lines:
                    yield from hdfs_rows(lines, HDFS_ARCHIVE, "zenodo:8196385")


def family(text):
    return re.sub(r"\d+(?:\.\d+)?", "<n>", " ".join(text.lower().split()))


def word_shingles(text):
    words = text.casefold().split()
    return {hashlib.blake2b(" ".join(words[i:i + 5]).encode(), digest_size=8).digest()
            for i in range(len(words) - 4)}


class DuplicateIndex:
    """Candidate retrieval via stable sampled five-word shingles, then exact Jaccard."""
    def __init__(self):
        self.exact = set()
        self.postings = defaultdict(list)
        self.signatures = []

    def add(self, text):
        exact = normalized_fingerprint(text)
        if exact in self.exact:
            return "exact"
        shingles = word_shingles(text)
        keys = sorted(shingles)[:8]
        candidates = {i for key in keys for i in self.postings.get(key, [])}
        for i in candidates:
            other = self.signatures[i]
            if len(shingles & other) / len(shingles | other) >= 0.85:
                return "near"
        self.exact.add(exact)
        for key in keys:
            self.postings[key].append(len(self.signatures))
        self.signatures.append(shingles)
        return None


def validate_corpus(path):
    """Verify stored bytes, hashes and group isolation independently of ingestion."""
    groups = defaultdict(set)
    seen = set()
    counts = Counter()
    for row in pq.read_table(path).to_pylist():
        raw = row["text"].encode("utf-8", errors="strict")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row["sha256"] or len(raw) != row["utf8_bytes"]:
            raise ValueError("corpus content or byte count mismatch")
        if digest in seen:
            raise ValueError("duplicate content in output")
        seen.add(digest)
        groups[row["domain"], row["group"]].add(row["split"])
        counts[row["split"]] += 1
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("cross-split group leakage")
    return {"records": len(seen), "groups": len(groups), "split_records": dict(counts)}


def ingest(output, domains, quotas=None, *, archive_logs=False, reuse=()):
    quotas = QUOTAS if quotas is None else quotas
    output.mkdir(parents=True, exist_ok=True)
    index = DuplicateIndex()
    # Seed the index with the fixed external math evaluation split, and freeze it out of training.
    test_url = raw_url("openai/grade-school-math", GSM, "grade_school_math/data/test.jsonl")
    test_lines = fetch(test_url).decode().splitlines()
    for line in test_lines:
        row = json.loads(line)
        index.add(row["question"])
        index.add(row["question"] + "\n" + row["answer"])
    excluded_families = set()
    for line in test_lines:
        excluded_families.add(family(json.loads(line)["question"]))
    manifest = {}
    combined = []
    reusable = defaultdict(list)
    for parent in reuse:
        prior = json.loads(parent.with_name("manifest.json").read_text(encoding="utf-8"))
        if sha256_file(parent) != prior["parquet_sha256"]:
            raise ValueError("reuse artifact SHA-256 mismatch")
        for row in pq.read_table(parent).to_pylist():
            record = prior[row["domain"]]
            if record.get("bytes", 0) >= quotas[row["domain"]] and not record["error"]:
                reusable[row["domain"]].append((
                    row["text"], row["source"], row["source_revision"], row["license"], row["group"],
                ))
    for domain in domains:
        counts = Counter()
        error = None
        try:
            candidates = reusable.get(domain) or source_rows(
                domain, quotas[domain], archive_logs=archive_logs)
            if domain == "logs" and not any(row[-1] != "HDFS" for row in reusable.get(domain, [])):
                candidates = chain(log_holdouts(), candidates)
            for content, source, revision, license_id, group in candidates:
                if domain == "math" and group in excluded_families:
                    counts["evaluation_family"] += 1
                    continue
                try:
                    raw = content.encode("utf-8", errors="strict")
                except UnicodeError:
                    counts["invalid_utf8"] += 1
                    continue
                if not raw or len(raw) > 120_000:
                    counts["size_skip"] += 1
                    continue
                if (duplicate := index.add(content)) is not None:
                    counts[duplicate] += 1
                    continue
                bucket = int(hashlib.sha256(f"{domain}:{group}".encode()).hexdigest()[:8], 16) % 100
                split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
                if domain == "code":
                    split = CODE_SPLITS[group]
                if domain == "logs":
                    split = LOG_SPLITS[group]
                combined.append({
                    "domain": domain, "text": content, "source": source, "source_revision": revision,
                    "license": license_id, "group": group, "split": split, "utf8_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                })
                counts["bytes"] += len(raw)
                counts[split] += 1
                if counts["bytes"] >= quotas[domain]:
                    break
        except Exception as exc:  # noqa: BLE001 - source boundaries preserve partial evidence.
            error = f"{type(exc).__name__}: {exc}"
        manifest[domain] = {
            **counts, "actual_bytes": counts["bytes"], "target_bytes": quotas[domain], "error": error,
            "quota_met": counts["bytes"] >= quotas[domain],
        }
    if combined:
        path = output / "corpus.parquet"
        pq.write_table(pa.Table.from_pylist(combined), path, compression="zstd")
        manifest["parquet_sha256"] = sha256_file(path)
        manifest["integrity"] = validate_corpus(path)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--domains", nargs="+", choices=QUOTAS, default=list(QUOTAS))
    parser.add_argument("--scale", choices=SCALE_MULTIPLIERS, default="pilot")
    parser.add_argument("--validated-pilot", type=Path)
    parser.add_argument("--archive-logs", action="store_true")
    parser.add_argument("--reuse", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    quotas = QUOTAS
    if args.scale != "pilot":
        if args.validated_pilot is None:
            parser.error("corpus scales above pilot require a validated external pilot manifest")
        prior = json.loads(args.validated_pilot.read_text(encoding="utf-8"))
        if any(
            not prior.get(domain, {}).get("quota_met") or prior[domain].get("error")
            or not all(prior[domain].get(split) for split in ("train", "validation", "test"))
            for domain in QUOTAS
        ):
            parser.error("pilot lacks quota, source integrity, or split coverage")
        corpus = args.validated_pilot.with_name("corpus.parquet")
        if prior.get("parquet_sha256") != sha256_file(corpus):
            parser.error("pilot corpus SHA-256 mismatch")
        quotas = {domain: quota * SCALE_MULTIPLIERS[args.scale] for domain, quota in QUOTAS.items()}
    ingest(args.output, args.domains, quotas, archive_logs=args.archive_logs, reuse=args.reuse)
