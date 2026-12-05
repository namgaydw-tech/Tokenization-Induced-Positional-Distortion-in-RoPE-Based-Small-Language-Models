"""Report domain-specific calibration sensitivity and a local fragmentation proxy."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import pyarrow.parquet as pq

from rope_research.data.download import sha256_file
from rope_research.phase5_analysis import plot
from rope_research.phase5_data import atomic_json
from rope_research.phase6_audit import csv_table


def run(synthetic, external, output):
    output.mkdir(parents=True, exist_ok=True)
    buckets, local = defaultdict(list), defaultdict(list)
    for source, path in (("synthetic", synthetic), ("external_validation", external)):
        for r in pq.read_table(path).to_pylist():
            if r["signed"] is None:
                continue
            if r["policy"] == "quartile":
                buckets[source, r["domain"], r["reference"], r["tokenizer"]].append(abs(r["signed"]))
            if source == "external_validation" and r["reference"] == "character_shared":
                local[r["domain"], r["tokenizer"], r["policy"]].append((
                    r["character_distance"], r["anchor_a_tokens"] + r["anchor_b_tokens"],
                    abs(r["local_residual"]),
                ))
    stats, ranks = [], defaultdict(dict)
    for (source, domain, ref, family), values in sorted(buckets.items()):
        mean = fmean(values)
        stats.append({"source": source, "domain": domain, "reference": ref, "family": family,
                      "mean_absolute_discrepancy": mean, "intervals": len(values)})
        ranks[source, domain, ref][family] = mean
    reversed_domains = []
    for source, domain in sorted({(s, d) for s, d, _ in ranks}):
        keys = ranks[source, domain, "character_shared"]
        shared = min(keys, key=keys.__getitem__)
        keys = ranks[source, domain, "character_specific"]
        own = min(keys, key=keys.__getitem__)
        reversed_domains.append({"source": source, "domain": domain, "shared_winner": shared,
                                 "own_winner": own, "winner_changed": shared != own})
    regressions = []
    for (domain, family, policy), values in sorted(local.items()):
        distance, fragments, residual = np.array(values).T
        design = np.column_stack([np.ones(len(values)), np.log1p(distance), fragments])
        total = float(np.sum((residual - residual.mean())**2))
        errors = []
        for width in (2, 3):
            x = design[:, :width]
            errors.append(float(np.sum((residual - x @ np.linalg.lstsq(x, residual, rcond=None)[0])**2)))
        regressions.append({"domain": domain, "family": family, "anchor_policy": policy, "intervals": len(values),
                            "anchor_fragmentation_incremental_r2": max(0, (errors[0] - errors[1]) / total)
                            if total and len(values) > 3 else None})
    csv_table(output / "domain-calibration.csv", stats)
    csv_table(output / "domain-ranking.csv", reversed_domains)
    csv_table(output / "anchor-fragmentation-proxy.csv", regressions)
    for source, _ in (("synthetic", synthetic), ("external_validation", external)):
        traces = defaultdict(list)
        for r in stats:
            if r["source"] == source and r["reference"].startswith("character"):
                traces[f"{r['family']}/{r['reference']}"].append(
                    (r["domain"], r["mean_absolute_discrepancy"], r["intervals"])
                )
        plot(output, source + "-calibration", traces, "Mean absolute discrepancy")
    atomic_json(output / "geometry-provenance.json", {
        "synthetic_sha256": sha256_file(synthetic), "external_sha256": sha256_file(external),
        "winner_change": reversed_domains, "proxy": "descriptive in-sample incremental R²",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("synthetic", "external", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.synthetic, args.external, args.output)
