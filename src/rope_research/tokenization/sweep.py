"""Bounded tokenizer capacity audit on one held-out document population."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from rope_research.alignment.spans import intersecting_token_indices, quartile_anchor_pair
from rope_research.data.download import sha256_file
from rope_research.mathematics.distortion import rope_frequencies
from rope_research.paths import ResearchPaths
from rope_research.tokenization.train import train_tokenizer

FAMILIES = ("bpe", "wordpiece_reversible", "unigram", "wordpiece")
VOCABULARIES = (1024, 2048, 4096, 8192, 16384)


def encoded_metrics(tokenizer, held):
    texts = [row["text"] for row in held]
    encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
    decoded = tokenizer.decode_batch([enc.ids for enc in encoded], skip_special_tokens=False)
    unknown = tokenizer.token_to_id("[UNK]")
    rows = []
    for doc, enc, restored in zip(held, encoded, decoded, strict=True):
        misses = enc.ids.count(unknown)
        rows.append({
            "document_sha256": doc["sha256"], "domain": doc["domain"], "tokens": len(enc.ids),
            "bytes": doc["utf8_bytes"], "characters": len(doc["text"]), "unknown_tokens": misses,
            "lossless": restored == doc["text"] and not misses,
        })
    used = len({token for enc in encoded for token in enc.ids} - {unknown})
    return encoded, rows, used


def geometry(encoded, held, common, scale):
    frequencies = rope_frequencies(64)
    records = []
    for enc, doc in zip(encoded, held, strict=True):
        if doc["sha256"] not in common or len(doc["text"]) < 2:
            continue
        a, b = quartile_anchor_pair(doc["text"])
        first = intersecting_token_indices(enc.offsets, *a)
        second = intersecting_token_indices(enc.offsets, *b)
        if not first or not second:
            continue
        token_distance = second[0] - first[0]
        lengths = (b[0] - a[0], len(doc["text"][a[0]:b[0]].encode("utf-8")))
        for axis, distance, factor in zip(("character", "byte"), lengths, scale, strict=True):
            error = token_distance - distance / factor
            records.append({
                "document_sha256": doc["sha256"], "domain": doc["domain"], "axis": axis,
                "axis_distance": distance, "token_distance": token_distance,
                "anchor_tokens": len(first) + len(second), "ambiguous": max(len(first), len(second)) > 1,
                "signed_discrepancy": error, "mean_phase": float(np.mean(1 - np.cos(error * frequencies))),
            })
    return records


def run(corpus, expected_hash, output, sizes):
    digest = sha256_file(corpus)
    if digest != expected_hash:
        raise ValueError("corpus differs from expected SHA-256")
    snapshot = output / "sweep.json"
    pinned_fits = {}
    if snapshot.is_file():
        pinned = json.loads(snapshot.read_text(encoding="utf-8"))
        frozen_sizes = sorted({fit["requested_vocab"] for fit in pinned["fits"]})
        if pinned["corpus_sha256"] != digest or frozen_sizes != list(sizes):
            raise ValueError("change corpus or vocabulary grid in a new output directory")
        for fit in pinned["fits"]:
            path = output / "tokenizers" / str(fit["requested_vocab"]) / fit["family"] / "tokenizer.json"
            if not path.is_file() or sha256_file(path) != fit["tokenizer_sha256"]:
                raise ValueError(f"missing or changed frozen tokenizer: {path}")
            pinned_fits[fit["requested_vocab"], fit["family"]] = fit
    from rope_research.audit import draw

    columns = ["text", "sha256", "utf8_bytes", "domain"]
    train = pq.read_table(corpus, columns=["text"], filters=[("split", "=", "train")])["text"].to_pylist()
    held = pq.read_table(corpus, columns=columns, filters=[("split", "=", "validation")]).to_pylist()
    if not train or not held or len({r["sha256"] for r in held}) != len(held):
        raise ValueError("expected nonempty training and unique validation documents")
    output.mkdir(parents=True, exist_ok=True)
    common = {row["sha256"] for row in held}
    nchar, nbyte = sum(map(len, train)), sum(len(text.encode("utf-8")) for text in train)
    fits, coverage, geometries, retained = [], [], [], []
    for size in sizes:
        for family in FAMILIES:
            path = output / "tokenizers" / str(size) / family
            if prior := pinned_fits.get((size, family)):
                tok = Tokenizer.from_file(str(path / "tokenizer.json"))
                steps = prior["train_tokens"]
                training_hash = prior["training_sha256"]
            else:
                tok = train_tokenizer(family, train, size, path)
                steps = sum(len(enc.ids) for enc in tok.encode_batch(train, add_special_tokens=False))
                training_hash = json.loads((path / "metadata.json").read_text(encoding="utf-8"))["training_sha256"]
            encoded, rows, used = encoded_metrics(tok, held)
            fit = {
                "family": family, "requested_vocab": size, "actual_vocab": tok.get_vocab_size(),
                "validation_used_excluding_unk": used, "train_tokens": steps,
                "tokenizer_sha256": sha256_file(path / "tokenizer.json"),
                "training_sha256": training_hash,
            }
            fits.append(fit)
            coverage.extend({**fit, **row} for row in rows)
            if family != "wordpiece":
                common.intersection_update(r["document_sha256"] for r in rows if r["lossless"])
                retained.append((fit, encoded, (nchar / steps, nbyte / steps)))
            print(f"{family} {size}: {tok.get_vocab_size()} vocabulary entries", flush=True)
    for fit, encoded, scale in retained:
        geometries.extend({**fit, **row} for row in geometry(encoded, held, common, scale))
    aligned_counts = defaultdict(int)
    for row in geometries:
        aligned_counts[row["document_sha256"], row["axis"]] += 1
    paired = {doc for (doc, axis), count in aligned_counts.items() if axis == "character"
              and count == aligned_counts[doc, "byte"] == len(retained)}
    geometries = [r for r in geometries if r["document_sha256"] in paired]
    if not geometries:
        raise ValueError("common lossless validation subset has no aligned pairs")

    panels, by_domain_phase = defaultdict(list), defaultdict(list)
    for row in geometries:
        key = row["family"], row["requested_vocab"], row["axis"]
        panels[key].append(row)
        by_domain_phase[(*key, row["domain"])].append(row["mean_phase"])
    phase, discrepancy = defaultdict(list), defaultdict(list)
    reconstruction, utilization = defaultdict(list), defaultdict(list)
    summary = []
    for (family, size, axis), rows in sorted(panels.items()):
        absolute = [abs(row["signed_discrepancy"]) for row in rows]
        summary.append({"family": family, "requested_vocab": size, "axis": axis, "pairs": len(rows),
                        "ambiguous_pairs": sum(r["ambiguous"] for r in rows),
                        "median_abs_discrepancy": median(absolute), "mean_abs_discrepancy": fmean(absolute),
                        "mean_phase": fmean(row["mean_phase"] for row in rows)})
        if axis == "character":
            phase[family].append((size, summary[-1]["mean_phase"], len(rows)))
            discrepancy[family].append((size, summary[-1]["median_abs_discrepancy"], len(rows)))
    for fit in fits:
        rows = [r for r in coverage if (r["family"], r["requested_vocab"]) ==
                (fit["family"], fit["requested_vocab"])]
        fit["lossless_documents"] = sum(r["lossless"] for r in rows)
        fit["validation_tokens"] = sum(r["tokens"] for r in rows)
        fit["unknown_tokens"] = sum(r["unknown_tokens"] for r in rows)
        reconstruction[fit["family"]].append((fit["requested_vocab"], fit["lossless_documents"] / len(held), len(held)))
        utilization[fit["family"]].append((fit["requested_vocab"],
                                           fit["validation_used_excluding_unk"] / fit["actual_vocab"], len(held)))
    domain_summary = [{"family": family, "requested_vocab": size, "axis": axis, "domain": domain,
                       "pairs": len(values), "mean_phase": fmean(values)}
                      for (family, size, axis, domain), values in sorted(by_domain_phase.items())]
    for name, records in (("coverage", coverage), ("positions", geometries), ("geometry-summary", summary)):
        pq.write_table(pa.Table.from_pylist(records), output / f"{name}.parquet", compression="zstd")
    for name, series, label in (("reconstruction", reconstruction, "Exact validation reconstruction"),
                                ("utilization", utilization, "Fraction of vocabulary observed in validation"),
                                ("phase", phase, "Mean circular discrepancy"),
                                ("distance", discrepancy, "Median absolute position discrepancy")):
        draw(output, name, series, label, line=True, formats=("svg", "pdf", "png"),
             xlabel="Requested vocabulary size")
    by_domain = defaultdict(int)
    for row in held:
        if row["sha256"] in common:
            by_domain[row["domain"]] += 1
    metadata = {
        "corpus_sha256": digest, "training_documents": len(train), "training_bytes": nbyte,
        "validation_documents": len(held), "common_lossless_by_domain": dict(sorted(by_domain.items())),
        "common_documents": len(common), "common_aligned_documents": len(paired),
        "fits": fits, "geometry": summary, "geometry_by_domain": domain_summary,
        "output_sha256": {p.name: sha256_file(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "sweep.json"},
    }
    temporary = snapshot.with_suffix(".partial")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(snapshot)


if __name__ == "__main__":
    paths = ResearchPaths.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=paths.datasets / "external-010-final/corpus.parquet")
    parser.add_argument("--sha256", required=True, help="expected corpus SHA-256 from its manifest")
    parser.add_argument("--output", type=Path, default=paths.experiments / "foundation-validation/vocabulary")
    parser.add_argument("--sizes", nargs="+", type=int, choices=VOCABULARIES, default=VOCABULARIES)
    args = parser.parse_args()
    run(args.corpus, args.sha256, args.output, sorted(set(args.sizes)))
