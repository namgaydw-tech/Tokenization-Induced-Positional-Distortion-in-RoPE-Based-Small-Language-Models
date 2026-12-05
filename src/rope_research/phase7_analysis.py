"""Preserved-regime audits, paired contrasts and fixed-seed replication analysis."""

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

import numpy as np
import pyarrow.parquet as pq

from rope_research.data.download import sha256_file
from rope_research.phase5_analysis import experiments, plot
from rope_research.phase5_data import atomic_json, token_path
from rope_research.phase6_audit import analyse, csv_table, require, verify
from rope_research.phase6_compute import audit

REFERENCE_CAP = 232_092_325_183_488
FAMILIES = ("bpe", "wordpiece_reversible", "unigram")
DOMAINS = ("natural", "code", "science", "logs", "math")


def regime(root, config, frozen, fit, output, *, cap=None, generate=True):
    output.mkdir(parents=True, exist_ok=True)
    rows, pending = verify(root, config, frozen, fit, flops=cap)
    csv_table(output / "verified-runs.csv", rows)
    state = {
        "complete": len(rows), "pending": pending, "cap": cap,
        "optimizer_seconds": sum(r["optimizer_seconds"] for r in rows),
        "last_segment_wall_seconds": sum(r["last_segment_wall_seconds"] for r in rows),
        "bytes": sum(r["bytes"] for r in rows), "steps": sum(r["steps"] for r in rows),
        "estimated_flops": sum(r["flops"] for r in rows),
        "protocol_sha256": sha256_file(config),
    }
    atomic_json(output / "verification.json", state)
    print(root.name, state, flush=True)
    if not pending and generate:
        analyse(rows, output, regime="Compute-matched" if cap else "Exposure-matched")
        experiments(root, output)
    return rows, pending


def index(rows):
    return {(r["seed"], r["family"], r["mode"]): r for r in rows}


def compare(exposure, compute, output):
    require(len(exposure) == len(compute) == 27, "need both complete regimes")
    baseline, constrained = index(exposure), index(compute)
    require(set(baseline) == set(constrained), "regime identities differ")
    outcomes = ("bpb_byte_weighted", "bpb_macro", "bpb_without_code",
                *(f"bpb_{domain}" for domain in DOMAINS), "candidate_correct", "exact_match")
    data, summaries, tradeoff = [], [], defaultdict(list)
    for (seed, family, mode), row in sorted(constrained.items()):
        tradeoff[f"{family}/{mode}"].append((row["bytes"] / 1e6, row["bpb_byte_weighted"], 1))
        if mode != "character":
            continue
        for comparator in ("standard", "rescaled"):
            key = seed, family, comparator
            for outcome in outcomes:
                exposed = baseline[seed, family, mode][outcome] - baseline[key][outcome]
                limited = row[outcome] - constrained[key][outcome]
                data.append({"seed": seed, "family": family, "baseline": comparator, "metric": outcome,
                             "exposure_delta": exposed, "compute_delta": limited,
                             "compute_minus_exposure": limited - exposed})
    grouped = defaultdict(list)
    for row in data:
        grouped[row["family"], row["baseline"], row["metric"]].append(row)
    for (family, comparator, metric), rows in sorted(grouped.items()):
        delta = [r["compute_minus_exposure"] for r in rows]
        summaries.append({
            "family": family, "baseline": comparator, "metric": metric,
            "exposure_mean": fmean(r["exposure_delta"] for r in rows),
            "compute_mean": fmean(r["compute_delta"] for r in rows),
            "difference_mean": fmean(delta), "difference_sd": stdev(delta), "seeds": len(delta),
        })
    csv_table(output / "regime-paired-seeds.csv", data)
    csv_table(output / "regime-summary.csv", summaries)
    plot(output, "compute-exposure-tradeoff", tradeoff, "Compute-matched test BPB")
    plot(output, "train-memory", {
        label: [(f"{row['family']}/{row['mode']}", row["peak_allocated"] / 2**20, 1)
                for row in records]
        for label, records in (("exposure", exposure), ("compute", compute))
    }, "Peak allocated GPU memory (MiB)")


def one_sided(deltas):
    """Exact sign flips at the independent-seed level, testing improvement < 0."""
    require(bool(deltas), "empty seed sample")
    average = fmean(deltas)
    sd = stdev(deltas) if len(deltas) > 1 else None
    trials = [fmean(d * s for d, s in zip(deltas, signs))
              for signs in itertools.product((-1, 1), repeat=len(deltas))]
    critical = {5: 2.776445105, 8: 2.364624251}.get(len(deltas))
    margin = critical * sd / math.sqrt(len(deltas)) if critical and sd is not None else None
    return {"n": len(deltas), "mean": average, "sd": sd, "dz": average / sd if sd else None,
            "nominal_t_ci95": [average - margin, average + margin] if margin is not None else None,
            "p_exact_lower": sum(x <= average + 1e-12 for x in trials) / len(trials)}


def replicate(exposure, independent, output):
    output.mkdir(parents=True, exist_ok=True)
    require(len(independent) == 45, "independent matrix incomplete")
    data = index(independent)
    exploratory = index(exposure)
    seeds = sorted({r["seed"] for r in independent})
    require(seeds == [314, 2718, 4096, 8191, 10007], "wrong independent seeds")
    require(not set(exploratory).intersection(data), "seeds are not independent")
    rows, primary, combined = [], {}, {}
    previous = 0.0
    def by_seed(indexed, ids, comparator):
        return [fmean(indexed[s, family, "character"]["bpb_byte_weighted"]
                      - indexed[s, family, comparator]["bpb_byte_weighted"] for family in FAMILIES)
                for s in ids]

    for comparator in ("rescaled", "standard"):
        deltas = by_seed(data, seeds, comparator)
        result = one_sided(deltas)
        # Fixed sequence: the second comparison inherits the first gate.
        previous = max(previous, result["p_exact_lower"])
        primary[comparator] = {**result, "p_fixed_sequence": previous, "reject_at_0_05": previous <= 0.05}
        pool = by_seed(exploratory, sorted({r["seed"] for r in exposure}), comparator) + deltas
        summary = one_sided(pool)
        summary.pop("p_exact_lower")
        combined[comparator] = summary
        for seed, delta in zip(seeds, deltas):
            rows.append({"seed": seed, "baseline": comparator, "family_mean_delta": delta})
    csv_table(output / "replication-seed-effects.csv", rows)
    atomic_json(output / "replication-primary.json", {
        "independent": primary, "combined_descriptive_only": combined, "seeds": seeds,
        "unit": "one training seed, averaging separately paired differences across three tokenizers",
    })
    plot(output, "independent-paired-seeds", {
        control: [(r["seed"], r["family_mean_delta"], 3) for r in rows if r["baseline"] == control]
        for control in primary
    }, "CA minus baseline BPB")


def geometry_association(path, regimes, output):
    # Geometry is measured on validation. Held-out BPB comes from the domain test split.
    groups = defaultdict(list)
    bins = defaultdict(list)
    for row in pq.read_table(path).to_pylist():
        if row["aligned"] and row["policy"] == "quartile":
            bins[row["tokenizer"], row["domain"], row["reference"]].append(row)
            if row["reference"] == "character_shared":
                groups[row["tokenizer"], row["domain"]].append(row)
    specifications = {}
    for label, normalise in (("absolute", False), ("per_codepoint", True)):
        specifications[label] = {
            key: tuple(fmean(abs(r[component]) / (r["character_distance"] if normalise else 1)
                             for r in rows) for component in ("global_mismatch", "local_residual"))
            for key, rows in groups.items()
        }
    observations = []
    for label, records in regimes.items():
        values = index(records)
        for seed in sorted({r["seed"] for r in records}):
            y = np.array([values[seed, f, "character"][f"bpb_{d}"]
                          - values[seed, f, "standard"][f"bpb_{d}"] for f in FAMILIES for d in DOMAINS])
            domains = np.tile(DOMAINS, len(FAMILIES))
            for specification, features in specifications.items():
                x = np.array([[1, *features[f, d]] for f in FAMILIES for d in DOMAINS])
                for held in DOMAINS:
                    right = domains == held
                    for exclude_code in (False, True):
                        if exclude_code and held == "code":
                            continue
                        left = ~right & ((domains != "code") if exclude_code else True)
                        error = []
                        for width in (2, 3):
                            fit = np.linalg.lstsq(x[left, :width], y[left], rcond=None)[0]
                            error.append(float(np.mean((y[right] - x[right, :width] @ fit)**2)))
                        observations.append({"regime": label, "seed": seed, "held_domain": held,
                                             "coordinates": specification, "excluded_code": exclude_code,
                                             "global_only_mse": error[0], "global_plus_local_mse": error[1],
                                             "mse_difference": error[1] - error[0]})
    csv_table(output / "geometry-held-domain.csv", observations)
    stats, sets = [], defaultdict(lambda: defaultdict(list))
    for row in observations:
        key = row["regime"], row["coordinates"], row["excluded_code"]
        sets[key][row["seed"]].append(row["mse_difference"])
    for (label, specification, exclude_code), by_seed in sets.items():
        effects = [fmean(v) for v in by_seed.values()]
        require(all(math.isfinite(x) for x in effects), "nonfinite geometry association")
        stats.append({"regime": label, "coordinates": specification, "excluded_code": exclude_code,
                      "mean_mse_change": fmean(effects), "seed_sd": stdev(effects),
                      "seed_min": min(effects), "seed_max": max(effects), "seeds": len(effects)})
    csv_table(output / "geometry-association.csv", stats)
    decomposition = []
    for (family, domain, reference), rows in sorted(bins.items()):
        x = np.array([r["local_density"] for r in rows])
        decomposition.append({"family": family, "domain": domain, "calibration": reference,
                              "n_intervals": len(rows), "mean_absolute_discrepancy": fmean(
                                  abs(r["signed"]) for r in rows),
                              "mean_absolute_local": fmean(abs(r["local_residual"]) for r in rows),
                              "mean_absolute_global": fmean(abs(r["global_mismatch"]) for r in rows),
                              "local_rate_p10": np.quantile(x, 0.1), "local_rate_median": np.median(x),
                              "local_rate_p90": np.quantile(x, 0.9),
                              "mean_circular_discrepancy": fmean(fmean(r["phase"]) for r in rows)})
    csv_table(output / "calibration-by-domain.csv", decomposition)
    for domain in DOMAINS:
        plot(output, f"calibration-{domain}", {
            family: [(r["calibration"], r["mean_absolute_discrepancy"], r["n_intervals"])
                     for r in decomposition if r["family"] == family and r["domain"] == domain]
            for family in FAMILIES
        }, "Mean absolute position discrepancy (token coordinate units)")
    for name, title, columns in (
        ("density-decomposition", "Mean absolute contribution (token coordinate units)",
         ("mean_absolute_global", "mean_absolute_local", "mean_absolute_discrepancy")),
        ("fragmentation-distribution", "Local tokens per Unicode code point",
         ("local_rate_p10", "local_rate_median", "local_rate_p90")),
    ):
        plot(output, name, {
            column: [(f"{r['domain']}/{r['family']}", r[column], r["n_intervals"])
                     for r in decomposition if r["calibration"] == "character_shared"]
            for column in columns
        }, title)


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    exposed, pending = regime(args.exposure, args.config, args.frozen, args.fit,
                              args.output / "exposure", generate=False)
    require(not pending, "original matrix audit incomplete")
    computed, pending = regime(args.compute, args.config, args.frozen, args.fit,
                               args.output / "compute", cap=REFERENCE_CAP, generate=not args.status)
    if args.status:
        return
    require(not pending, "wait for all compute runs")
    compare(exposed, computed, args.output)
    geometry_association(args.geometry, {"exposure": exposed, "compute": computed}, args.output)
    if args.replication:
        require(args.replication_config is not None, "replication configuration is required")
        fresh, pending = regime(args.replication, args.replication_config, args.frozen, args.fit,
                                args.output / "independent", generate=False)
        require(not pending, "wait for all independent exposure runs")
        replicate(exposed, fresh, args.output / "independent")
        # Exploratory per-configuration summaries remain separate from the confirmatory gate.
        analyse(fresh, args.output / "independent", regime="Independent replication")
        experiments(args.replication, args.output / "independent")
    if args.corpus:
        require(args.tokenizers is not None, "the proxy replay needs frozen tokenizers")
        shape_output = args.output / "compute-shapes"
        reports = []
        for row in computed:
            report = audit(args.compute / row["run"] / "run.json", args.corpus, args.frozen,
                           token_path(args.tokenizers, row["family"]), shape_output / row["run"])
            reports.append({"run": row["run"], **report})
        csv_table(shape_output / "index.csv", reports)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("exposure", "compute", "config", "frozen", "fit", "geometry", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--replication", type=Path)
    cli.add_argument("--replication-config", type=Path)
    cli.add_argument("--corpus", type=Path)
    cli.add_argument("--tokenizers", type=Path)
    cli.add_argument("--status", action="store_true")
    main(cli.parse_args())
