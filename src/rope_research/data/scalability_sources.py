"""Pinned, bounded sources for the separate external scalability corpus."""

import hashlib
import io
import json
import re
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from rope_research.data.download import sha256_file
from rope_research.data.external import FINEWEB, GSM, HDFS_ARCHIVE, family, fetch, raw_url

MATH_URL = "https://storage.googleapis.com/mathematics-dataset/mathematics_dataset-v1.0.tar.gz"
MATH_LICENSE = "https://github.com/google-deepmind/mathematics_dataset/blob/427f45075f84b8b9774950196ad63867ca20ffb3/LICENSE"
SUFFIXES = {"python": {".py"}, "c": {".c"}, "cpp": {".cc", ".cpp", ".cxx"},
            "java": {".java"}, "javascript": {".js", ".mjs", ".cjs"}}
VENDOR = {"vendor", "third_party", "third-party", "node_modules", "extern", "deps", "generated"}


def download(url, target, cap):
    if target.is_file():
        if target.stat().st_size > cap:
            raise ValueError(f"cached archive exceeds byte cap: {target.name}")
        return
    tmp = target.with_suffix(".partial")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as source, tmp.open("wb") as file:
                size = 0
                while chunk := source.read(1 << 20):
                    size += len(chunk)
                    if size > cap:
                        raise ValueError(f"source exceeds archive byte cap: {target.name}")
                    file.write(chunk)
            tmp.replace(target)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def record(text, source, revision, license_id, group, **fields):
    return {"text": text, "source": source, "source_revision": revision,
            "license": license_id, "group": group, **fields}


def code_rows(entry, cache, provenance):
    language, split, repo, revision, license_id, license_file = entry
    url = f"https://codeload.github.com/{repo}/zip/{revision}"
    path = cache / f"{repo.replace('/', '-')}-{revision}.zip"
    download(url, path, 90_000_000)
    with zipfile.ZipFile(path) as archive:
        root = archive.namelist()[0].split("/")[0]
        license_name = f"{root}/{license_file}"
        notice = archive.read(license_name)
        if len(notice) < 200:
            raise ValueError(f"missing license text at pinned revision for {repo}")
        provenance[repo] = {
            "revision": revision, "archive_sha256": sha256_file(path), "archive_bytes": path.stat().st_size,
            "language": language, "split": split, "license": license_id,
            "license_url": raw_url(repo, revision, license_file), "license_sha256": hashlib.sha256(notice).hexdigest(),
        }
        for item in sorted(archive.infolist(), key=lambda p: (-p.file_size, p.filename)):
            relative = item.filename.partition("/")[2]
            parts = Path(relative).parts
            if (not 500 <= item.file_size <= 120_000 or Path(relative).suffix not in SUFFIXES[language]
                    or set(parts).intersection(VENDOR) or ".min." in relative):
                continue
            try:
                body = archive.read(item).decode("utf-8", errors="strict")
            except UnicodeError:
                continue
            yield record(body, raw_url(repo, revision, relative), revision, license_id, repo,
                         split=split, language=language)


def natural_rows():
    from datasets import load_dataset

    repo = "HuggingFaceFW/fineweb-edu"
    for row in load_dataset(repo, "sample-10BT", revision=FINEWEB, split="train", streaming=True):
        url = row["url"]
        group = urllib.parse.urlsplit(url).netloc.casefold()
        if group:
            yield record(row["text"], f"{repo}:{row['id']}", FINEWEB, "ODC-By-1.0", group,
                         language="en")


def science_rows(provenance):
    cursor = "*"
    for _ in range(90):
        query = urllib.parse.urlencode({
            "q": 'doc_type:full AND publication_date:[2019-01-01T00:00:00Z TO 2023-12-31T23:59:59Z]',
            "fl": "id,title,abstract,publication_date,journal_key",
            "rows": 400, "sort": "id asc", "wt": "json", "cursorMark": cursor,
        })
        url = "https://api.plos.org/search?" + query
        for attempt in range(3):
            try:
                payload = fetch(url)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        response = json.loads(payload)
        provenance.setdefault("plos_pages", []).append({
            "query": url, "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload),
        })
        for row in response["response"]["docs"]:
            doi, abstract = row["id"], row.get("abstract")
            if not re.fullmatch(r"10\.1371/journal\.\w+\.\d+", doi) or not abstract or not row.get("title"):
                continue
            parts = abstract if isinstance(abstract, list) else [abstract]
            revision = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
            yield record("\n".join([row["title"], *parts]), "https://doi.org/" + doi, revision,
                         "PLOS CC BY terms", doi, language="en")
        next_cursor = response.get("nextCursorMark")
        if not next_cursor or next_cursor == cursor:
            return
        cursor = next_cursor


def log_rows(cache, provenance):
    path = cache / "HDFS_v1.zip"
    download(HDFS_ARCHIVE + "?download=1", path, 190_000_000)
    revision = sha256_file(path)
    provenance["hdfs_archive"] = {"url": HDFS_ARCHIVE, "archive_sha256": revision,
                                  "archive_bytes": path.stat().st_size, "release": "zenodo:8196385"}
    events = ("Receiving block", "Received block", "PacketResponder", "Deleting block",
              "Verification succeeded", "BLOCK* NameSystem.addStoredBlock")
    block = re.compile(r"\bblk_-?\d+\b")
    stamp = re.compile(r"^\d{6} (\d{6}) ")
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith("/HDFS.log") or n == "HDFS.log")
        with archive.open(name) as source:
            for i, line in enumerate(io.TextIOWrapper(source, encoding="utf-8", errors="replace"), 1):
                event = next((e for e in events if e in line), None)
                session, clock = block.search(line), stamp.match(line)
                if event and session and clock:
                    alias = hashlib.sha256(session[0].encode()).hexdigest()[:16]
                    text = f"time={clock[1]} event={event} session={alias}"
                    yield record(text, f"{HDFS_ARCHIVE}#{name}:L{i}", revision,
                                 "Loghub research terms", f"HDFS:{alias}", language="structured")


def gsm_rows(provenance):
    urls = {split: raw_url("openai/grade-school-math", GSM, f"grade_school_math/data/{split}.jsonl")
            for split in ("train", "test")}
    data = {}
    for split, url in urls.items():
        blob = fetch(url)
        provenance[f"gsm8k_{split}"] = {"url": url, "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob)}
        data[split] = [json.loads(line) for line in blob.splitlines()]
    blocked = {family(row["question"]) for row in data["test"]}
    for number, row in enumerate(data["train"], 1):
        group = family(row["question"])
        if group not in blocked:
            yield record(row["question"] + "\n" + row["answer"], f"{urls['train']}#L{number}", GSM,
                         "MIT", "GSM8K:" + hashlib.sha256(group.encode()).hexdigest(), language="en")


def deepmind_rows(cache, provenance):
    path = cache / "deepmind-180m.tgz"
    revision = sha256_file(path)
    provenance["deepmind_archive_prefix"] = {
        "url": MATH_URL, "license_url": MATH_LICENSE, "archive_prefix_sha256": revision,
        "archive_prefix_bytes": path.stat().st_size, "range": f"bytes=0-{path.stat().st_size - 1}",
    }
    visited = set()
    with tarfile.open(path, "r|gz") as archive:
        try:
            for item in archive:
                parts = item.name.split("/")
                if not item.isfile() or len(parts) != 3 or not parts[1].startswith("train-"):
                    continue
                module = Path(parts[2]).stem
                if module in visited or "__" not in module:
                    continue
                visited.add(module)
                member = archive.extractfile(item)
                size = 0
                for i, question in enumerate(member, 1):
                    answer = member.readline()
                    if not answer:
                        break
                    text = question.rstrip(b"\r\n").decode() + "\n" + answer.rstrip(b"\r\n").decode()
                    size += len(text.encode("utf-8"))
                    yield record(text, f"{MATH_URL}#{item.name}:{i}", revision, "Apache-2.0",
                                 f"DeepMind:{module}", language="en")
                    if size >= 920_000:
                        break
        except (EOFError, tarfile.ReadError):
            # The source here is a recorded HTTP range, not the complete release.
            provenance["deepmind_archive_prefix"]["prefix_end_reached"] = True
