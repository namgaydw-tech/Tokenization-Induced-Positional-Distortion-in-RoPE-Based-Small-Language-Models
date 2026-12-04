"""Primary-tokenizer geometry audit on the frozen raw validation text."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rope_research.alignment.spans import intersecting_token_indices
from rope_research.audit import anchors
from rope_research.data.download import sha256_file
from rope_research.mathematics.distortion import rope_frequencies
from rope_research.phase5_analysis import plot
from rope_research.phase5_data import FAMILIES, atomic_json, load_codec, load_frozen, token_path


def run(corpus, tokenizers, frozen, output):
    output.mkdir(parents=True, exist_ok=True)
    lengths, fitted = {}, Counter()
    codecs = {family: load_codec(token_path(tokenizers, family), family) for family in FAMILIES}
    for family, (tokenizer, _) in codecs.items():
        path = token_path(tokenizers, family)
        train = load_frozen(corpus, frozen, path, family, "train")
        counts = [len(tokenizer.encode(row["text"], add_special_tokens=False).ids) for row in train]
        units = {"character": sum(len(r["text"]) for r in train), "byte": sum(r["utf8_bytes"] for r in train)}
        total = sum(counts)
        lengths[family] = {unit: value / total for unit, value in units.items()}
        fitted[family] = total
    shared = {unit: sum(lengths[f][unit] * fitted[f] for f in FAMILIES) / sum(fitted.values())
              for unit in ("character", "byte")}
    frequencies = rope_frequencies(64)
    measurements = []
    fertility = Counter()
    for family, (tokenizer, codec) in codecs.items():
        rows = load_frozen(corpus, frozen, token_path(tokenizers, family), family, "validation")
        for row in rows:
            source = row["text"]
            enc = tokenizer.encode(source, add_special_tokens=False)
            chars = codec.positions(enc.ids)
            bytes_start = np.cumsum([0, *(len(codec.pieces[i]) for i in enc.ids[:-1])])
            fertility[family, row["domain"], "token"] += len(enc.ids)
            fertility[family, row["domain"], "word"] += len(source.split())
            for policy, a, b in anchors(source):
                first = intersecting_token_indices(enc.offsets, *a)
                second = intersecting_token_indices(enc.offsets, *b)
                payload = {
                    "id": row["sha256"], "domain": row["domain"], "tokenizer": family,
                    "policy": policy, "anchor_a_tokens": len(first), "anchor_b_tokens": len(second),
                    "aligned": bool(first and second), "character_distance": b[0] - a[0],
                    "byte_distance": len(source[a[0]:b[0]].encode()),
                }
                if not payload["aligned"]:
                    measurements.append(payload)
                    continue
                left, right = first[0], second[0]
                delta = right - left
                char_span = chars[right] - chars[left]
                byte_span = int(bytes_start[right] - bytes_start[left])
                payload.update({
                    "token_distance": delta, "prefix_character_span": char_span, "prefix_byte_span": byte_span,
                    "raw_character_start_error_a": enc.offsets[left][0] - chars[left],
                    "raw_character_start_error_b": enc.offsets[right][0] - chars[right],
                })
                for axis in ("character", "byte"):
                    distance = payload[f"{axis}_distance"]
                    own = lengths[family][axis]
                    r = delta / distance
                    local = distance * (r - 1 / own)
                    for label, scale in (("specific", own), ("shared", shared[axis])):
                        mismatch = distance * (1 / own - 1 / scale)
                        signed = delta - distance / scale
                        np.testing.assert_allclose(local + mismatch, signed, atol=1e-9)
                        measurements.append({
                            **payload, "reference": f"{axis}_{label}", "local_density": r,
                            "local_residual": local, "global_mismatch": mismatch,
                            "signed": signed, "phase": (1 - np.cos(signed * frequencies)).tolist(),
                        })
    # Derive schema from an aligned row so early failure rows retain nullable derived columns.
    aligned = next(row for row in measurements if row["aligned"])
    schema = pa.Table.from_pylist([aligned]).schema
    path = output / "geometry.parquet"
    pq.write_table(pa.Table.from_pylist(measurements, schema=schema), path, compression="zstd")
    atomic_json(output / "geometry.json", {
        "shared_scales": shared, "specific_scales": lengths, "training_tokens": fitted,
        "fertility": {f"{f}/{d}": fertility[f, d, "token"] / fertility[f, d, "word"]
                      for f, d, unit in fertility if unit == "word"},
        "aligned_measurements": sum(r["aligned"] for r in measurements),
        "unaligned_intervals": sum(not r["aligned"] for r in measurements),
        "geometry_sha256": sha256_file(path), "validation_manifest_sha256": sha256_file(frozen / "validation.json"),
    })
    figures(path)


def figures(path):
    rows = pq.read_table(path).to_pylist()
    bins = defaultdict(list)
    for row in rows:
        if row["aligned"] and row["policy"] == "quartile":
            bins["reference", row["tokenizer"], row["reference"]].append(abs(row["signed"]))
            if row["reference"] == "character_shared":
                bins["domain", row["tokenizer"], row["domain"]].append(abs(row["signed"]))
                for i, phase in enumerate(row["phase"]):
                    bins["frequency", row["tokenizer"], i].append(phase)
    grouped = defaultdict(lambda: defaultdict(list))
    for (figure, family, key), values in sorted(bins.items()):
        grouped[figure][family].append((key, float(np.mean(values)), len(values)))
    for figure, series in grouped.items():
        plot(path.parent, f"phase5-geometry-{figure}", series,
             "Mean circular discrepancy" if figure == "frequency" else "Mean absolute discrepancy",
             line=figure == "frequency")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("corpus", "tokenizers", "frozen", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    if args.figures_only:
        figures(args.output / "geometry.parquet")
    else:
        run(args.corpus, args.tokenizers, args.frozen, args.output)
