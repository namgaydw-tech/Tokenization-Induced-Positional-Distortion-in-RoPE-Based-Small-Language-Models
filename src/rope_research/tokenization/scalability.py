"""Corpus-scale tokenizer fits and matched intrinsic position measurements."""

import argparse
import hashlib
import json
import math
import os
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from rope_research.alignment.spans import intersecting_token_indices, quartile_anchor_pair
from rope_research.data.download import sha256_file
from rope_research.data.external import word_shingles
from rope_research.data.integrity import normalized_fingerprint
from rope_research.data.scalability import DOMAINS, write_json
from rope_research.mathematics.distortion import rope_frequencies
from rope_research.paths import ResearchPaths
from rope_research.tokenization.sweep import FAMILIES, VOCABULARIES
from rope_research.tokenization.train import train_tokenizer

LOSSLESS_FAMILIES = FAMILIES[:3]
COLUMNS = ["domain", "text", "sha256", "utf8_bytes", "group"]
ROTARY = rope_frequencies(64)


def snapshot(path, split):
    return pq.read_table(path, columns=COLUMNS, filters=[("split", "=", split)]).to_pylist()


def sample_validation(rows, cap):
    selected = defaultdict(list)
    for row in rows:
        selected[row["domain"]].append(row)
    return [r for domain in DOMAINS for r in sorted(selected[domain], key=lambda r: r["sha256"])[:cap]]


def old_group(row):
    group = row["group"]
    if row["domain"] == "natural":
        return urllib.parse.urlsplit(group).netloc.casefold()
    if row["domain"] == "math":
        return "GSM8K:" + hashlib.sha256(group.encode()).hexdigest()
    return group


def paired_validation(pilot, large_train):
    """Exclude detected normalized, group and lexical overlaps with large training."""
    groups = {(r["domain"], r["group"]) for r in large_train}
    hashes = {normalized_fingerprint(r["text"]) for r in large_train}
    eligible = [r for r in pilot if (r["domain"], old_group(r)) not in groups
                and normalized_fingerprint(r["text"]) not in hashes]
    signatures, postings = {}, defaultdict(list)
    for row in eligible:
        if row["domain"] == "logs":
            continue
        signature = word_shingles(row["text"])
        signatures[row["sha256"]] = signature
        for key in sorted(signature)[:8]:
            postings[key].append(row["sha256"])
    lexical = set()
    for row in large_train:
        if row["domain"] == "logs":
            continue
        signature = word_shingles(row["text"])
        possible = {i for key in sorted(signature)[:8] for i in postings.get(key, [])} - lexical
        for i in possible:
            held = signatures[i]
            if len(held & signature) >= 0.85 * len(held | signature):
                lexical.add(i)
    eligible = [r for r in eligible if r["sha256"] not in lexical]
    return eligible, {"pilot_validation": len(pilot), "kept": len(eligible),
                      "excluded_by_near_after_exact_and_group": len(lexical),
                      "excluded_by_exact": sum(normalized_fingerprint(r["text"]) in hashes for r in pilot),
                      "excluded_by_group": sum((r["domain"], old_group(r)) in groups for r in pilot)}


def token_total(tokenizer, texts):
    return sum(sum(len(enc.ids) for enc in tokenizer.encode_batch(texts[start:start + 128], add_special_tokens=False))
               for start in range(0, len(texts), 128))


def document_metrics(tokenizer, documents):
    for start in range(0, len(documents), 32):
        part = documents[start:start + 32]
        encoded = tokenizer.encode_batch([r["text"] for r in part], add_special_tokens=False)
        decoded = tokenizer.decode_batch([enc.ids for enc in encoded], skip_special_tokens=False)
        unk = tokenizer.token_to_id("[UNK]")
        for row, enc, output in zip(part, encoded, decoded, strict=True):
            text = row["text"]
            unknown = enc.ids.count(unk)
            a, b = quartile_anchor_pair(text)
            first = intersecting_token_indices(enc.offsets, *a)
            second = intersecting_token_indices(enc.offsets, *b)
            aligned = bool(first and second and b[0] > a[0])
            yield {"id": row["sha256"], "domain": row["domain"], "group": row["group"],
                   "tokens": len(enc.ids), "words": len(text.split()), "bytes": row["utf8_bytes"],
                   "lossless": output == text and not unknown, "unknown": unknown,
                   "anchor_tokens": len(first) + len(second),
                   "token_distance": second[0] - first[0] if aligned else None,
                   "character_distance": b[0] - a[0], "byte_distance": len(text[a[0]:b[0]].encode()),
                   "used_ids": sorted(set(enc.ids) - {unk})}


def write_parquet(path, rows):
    tmp = path.with_suffix(".partial")
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    tmp.replace(path)


def load_fit(path, summary):
    if sha256_file(path / "tokenizer.json") != summary["tokenizer_sha256"]:
        raise ValueError(f"tokenizer differs from registered fit {path}")
    return Tokenizer.from_file(str(path / "tokenizer.json"))


def fit_all(root, cohorts, train, corpus_hash):
    texts = [r["text"] for r in train]
    chars, nbytes = sum(map(len, texts)), sum(r["utf8_bytes"] for r in train)
    results = []
    for size in VOCABULARIES:
        for family in FAMILIES:
            base = root / "tokenizers" / str(size) / family
            report, records = base / "fit.json", base / "validation.parquet"
            tic = time.perf_counter()
            cpu = time.process_time()
            if report.is_file():
                fit = json.loads(report.read_text(encoding="utf-8"))
                if fit["corpus_sha256"] != corpus_hash or fit["validation_sha256"] != sha256_file(records):
                    raise ValueError(f"fit input or evaluation differs: {base}")
                load_fit(base, fit)
            else:
                tokenizer = train_tokenizer(family, texts, size, base)
                tokens = token_total(tokenizer, texts)
                measured = [{"cohort": label, **r} for label, docs in cohorts.items()
                            for r in document_metrics(tokenizer, docs)]
                write_parquet(records, measured)
                fit = {
                    "family": family, "size": size, "actual_vocab": tokenizer.get_vocab_size(),
                    "training_bytes": nbytes, "training_documents": len(train), "training_chars": chars,
                    "training_tokens": tokens, "corpus_sha256": corpus_hash,
                    "tokenizer_sha256": sha256_file(base / "tokenizer.json"), "validation_sha256": sha256_file(records),
                    "wall_seconds": time.perf_counter() - tic, "cpu_seconds": time.process_time() - cpu,
                }
                write_json(report, fit)
            results.append(fit)
            print(family, size, fit["actual_vocab"], round(fit["wall_seconds"], 2), flush=True)
    return results


def repeatability(root, fits, training, validation):
    results = []
    texts = [r["text"] for r in training]
    held = [r["text"] for r in validation]
    for fit in fits:
        if fit["size"] != 1024:
            continue
        family = fit["family"]
        baseline = load_fit(root / "tokenizers" / "1024" / family, fit)
        target = root / "fresh-refits" / "1024" / family
        saved = target / "comparison.json"
        if saved.exists():
            outcome = json.loads(saved.read_text(encoding="utf-8"))
            if outcome["first_sha256"] != fit["tokenizer_sha256"] or (
                outcome["second_sha256"] != sha256_file(target / "tokenizer.json")
            ):
                raise ValueError(f"fresh-fit artifacts differ from the recorded comparison: {family}")
        else:
            start = time.perf_counter()
            repeat = train_tokenizer(family, texts, 1024, target)
            a = baseline.encode_batch(held, add_special_tokens=False)
            b = repeat.encode_batch(held, add_special_tokens=False)
            first_hash, second_hash = fit["tokenizer_sha256"], sha256_file(target / "tokenizer.json")
            pairs = list(zip(a, b, strict=True))
            outcome = {
                "family": family, "vocab": 1024, "training_bytes": fit["training_bytes"], "validation_rows": len(held),
                "first_sha256": first_hash, "second_sha256": second_hash,
                "same_serialization": first_hash == second_hash,
                "same_tokens_and_offsets": sum(x.tokens == y.tokens and x.offsets == y.offsets for x, y in pairs),
                "same_token_ids": sum(x.ids == y.ids for x, y in pairs),
                "wall_seconds": time.perf_counter() - start,
            }
            write_json(saved, outcome)
        results.append(outcome)
        print("fresh refit", family, outcome["same_serialization"], outcome["same_tokens_and_offsets"], flush=True)
    return results


def joined_data(root, fits, pilot_root, pilot_meta, matched_docs):
    index = defaultdict(dict)
    for fit in fits:
        size, family = fit["size"], fit["family"]
        path = root / "tokenizers" / str(size) / family / "validation.parquet"
        rows = pq.read_table(path).to_pylist()
        for label in ("large_validation", "matched_pilot_validation"):
            index[label, "large"][size, family] = (fit, [r for r in rows if r["cohort"] == label])
    for fit in pilot_meta["fits"]:
        size, family = fit["requested_vocab"], fit["family"]
        path = pilot_root / "tokenizers" / str(size) / family
        tokenizer = load_fit(path, fit)
        index["matched_pilot_validation", "pilot"][size, family] = (
            {**fit, "actual_vocab": fit["actual_vocab"], "training_tokens": fit["train_tokens"]},
            list(document_metrics(tokenizer, matched_docs)),
        )
    return index


def report_geometry(index, pilot_train_chars, pilot_train_bytes):
    coverage, geometry = [], []
    common = {}
    for cohort in {key[0] for key in index}:
        relevant = [group for (label, _), group in index.items() if label == cohort]
        eligible = [{r["id"] for r in rows if r["lossless"] and r["token_distance"] is not None}
                    for group in relevant for (_, family), (_, rows) in group.items() if family in LOSSLESS_FAMILIES]
        common[cohort] = set.intersection(*eligible)
    for (cohort, scale), configs in sorted(index.items()):
        for (size, family), (fit, records) in sorted(configs.items()):
            groups = defaultdict(list)
            for row in records:
                groups["all"].append(row)
                groups[row["domain"]].append(row)
            for domain, rows in sorted(groups.items()):
                tokens = sum(r["tokens"] for r in rows)
                used = len({token for r in rows for token in r["used_ids"]})
                coverage.append({
                    "cohort": cohort, "fit_scale": scale, "vocab": size, "family": family, "domain": domain,
                    "documents": len(rows), "lossless": sum(r["lossless"] for r in rows),
                    "tokens": tokens, "bytes": sum(r["bytes"] for r in rows),
                    "bytes_per_token": sum(r["bytes"] for r in rows) / tokens,
                    "fertility": tokens / sum(r["words"] for r in rows), "unknown": sum(r["unknown"] for r in rows),
                    "vocabulary_utilization": used / fit["actual_vocab"],
                })
            nchar = fit.get("training_chars", pilot_train_chars)
            nbyte = fit.get("training_bytes", pilot_train_bytes)
            shared = fmean(configs[size, other][0]["training_tokens"] for other in LOSSLESS_FAMILIES)
            for row in records:
                if row["id"] not in common[cohort] or row["token_distance"] is None:
                    continue
                for axis, units in (("character", nchar), ("byte", nbyte)):
                    delta = row[f"{axis}_distance"]
                    distance = row["token_distance"]
                    for calibration, count in (("shared", shared), ("specific", fit["training_tokens"])):
                        mismatch = (fit["training_tokens"] - count) / units
                        local = distance / delta - fit["training_tokens"] / units
                        signed = delta * (local + mismatch)
                        geometry.append({
                            "cohort": cohort, "fit_scale": scale, "vocab": size, "family": family,
                            "domain": row["domain"], "group": row["group"], "id": row["id"], "axis": axis,
                            "calibration": calibration, "lossless": row["lossless"], "distance": delta,
                            "distance_bin": 2 ** int(math.log2(delta)), "anchor_tokens": row["anchor_tokens"],
                            "fragmentation_bin": min(row["anchor_tokens"], 4),
                            "local_density_residual": local, "global_mismatch_per_unit": mismatch,
                            "absolute_discrepancy": abs(signed), "phase": float(np.mean(1 - np.cos(signed * ROTARY))),
                        })
    return coverage, geometry, {label: len(ids) for label, ids in common.items()}


def run(paths, corpus, root):
    source = json.loads((corpus.parent / "manifest.json").read_text(encoding="utf-8"))
    digest = sha256_file(corpus)
    if digest != source["parquet_sha256"]:
        raise ValueError("large corpus SHA-256 differs from manifest")
    pilot = paths.datasets / "external-010-final/corpus.parquet"
    pilot_root = paths.experiments / "foundation-validation/vocabulary"
    pilot_meta = json.loads((pilot_root / "sweep.json").read_text(encoding="utf-8"))
    if sha256_file(pilot) != pilot_meta["corpus_sha256"]:
        raise ValueError("pilot corpus differs from frozen sweep")
    large_train = snapshot(corpus, "train")
    paired, exclusions = paired_validation(snapshot(pilot, "validation"), large_train)
    cohorts = {"large_validation": sample_validation(snapshot(corpus, "validation"), 256),
               "matched_pilot_validation": paired}
    if not all(cohorts.values()):
        raise ValueError("no validation coverage")
    root.mkdir(parents=True, exist_ok=True)
    plan = {"corpus_sha256": digest, "evaluation_sha256s": {k: [r["sha256"] for r in v] for k, v in cohorts.items()},
            "threads": os.getenv("RAYON_NUM_THREADS", "1"), "parallelism": os.getenv("TOKENIZERS_PARALLELISM", "false")}
    plan_path = root / "identity.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("sweep identity changed; use a new output directory")
    write_json(plan_path, plan)
    fits = fit_all(root, cohorts, large_train, digest)
    index = joined_data(root, fits, pilot_root, pilot_meta, paired)
    pilot_train = snapshot(pilot, "train")
    coverage, geometry, common = report_geometry(index, sum(len(r["text"]) for r in pilot_train),
                                                 pilot_meta["training_bytes"])
    write_parquet(root / "coverage.parquet", coverage)
    write_parquet(root / "geometry.parquet", geometry)
    repeats = repeatability(root, fits, large_train, cohorts["large_validation"])
    write_json(root / "measurements.json", {
        "corpus_sha256": digest, "fits": fits, "paired_exclusions": exclusions, "common_aligned": common,
        "validation_counts": {label: dict(Counter(r["domain"] for r in rows)) for label, rows in cohorts.items()},
        "fresh_refits": repeats,
        "sha256": {name: sha256_file(root / name) for name in ("coverage.parquet", "geometry.parquet")},
    })


if __name__ == "__main__":
    paths = ResearchPaths.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=paths.datasets / "external-100-v1/corpus.parquet")
    parser.add_argument("--output", type=Path, default=paths.experiments / "scalability-validation/vocabulary")
    args = parser.parse_args()
    run(paths, args.corpus, args.output)
