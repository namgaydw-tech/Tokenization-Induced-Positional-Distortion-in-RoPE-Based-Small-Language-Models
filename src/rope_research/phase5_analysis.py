"""Measurement-only Phase V figures and paired statistical summaries."""

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from rope_research.audit import draw
from rope_research.data.download import sha256_file
from rope_research.phase5_data import atomic_json


def holm(values):
    ordered = sorted(values, key=values.__getitem__)
    corrected = {}
    floor = 0
    for index, key in enumerate(ordered):
        floor = max(floor, (len(ordered) - index) * values[key])
        corrected[key] = min(1, floor)
    return corrected


def seed_effect(differences):
    x = np.asarray(differences, dtype=float)
    n = len(x)
    avg = float(x.mean())
    if n < 2:
        return {"paired_seeds": n, "mean_difference": avg, "sd": None, "p": None, "dz": None}
    sd = float(x.std(ddof=1))
    permutations = [abs(np.mean(x * signs)) for signs in itertools.product((-1, 1), repeat=n)]
    return {"paired_seeds": n, "mean_difference": avg, "sd": sd, "dz": avg / sd if sd else None,
            "p": float(np.mean(np.asarray(permutations) >= abs(avg) - 1e-12))}


def paired_bootstrap(control, treatment, metric, repetitions=2000):
    """Resample matched pairs within fixed template strata, conditional on a trained seed."""
    paired = defaultdict(list)
    left = {r["sample_id"]: r for r in control if r["common_fit"]}
    for row in treatment:
        reference = left.get(row["sample_id"])
        if reference and row["common_fit"]:
            paired[(row["template_family"], row["pair_id"])].append(
                float(row[metric]) - float(reference[metric])
            )
    strata = defaultdict(list)
    for (template, _), diffs in paired.items():
        if len(diffs) == 2:
            strata[template].append(np.mean(diffs))
    if not strata:
        raise ValueError("no complete matched pairs for bootstrap")
    rng = np.random.default_rng(2027)
    simulations = np.zeros(repetitions)
    count = 0
    for values in strata.values():
        data = np.array(values)
        simulations += rng.choice(data, size=(repetitions, len(data)), replace=True).sum(axis=1)
        count += len(data)
    return {"pairs": count, "templates": len(strata),
            "delta": float(sum(sum(values) for values in strata.values()) / count),
            "ci95": (np.quantile(simulations / count, [0.025, 0.975]).tolist())}


def plot(out, name, series, y, line=False):
    if series:
        draw(out, name, series, y, line=line, formats=("svg", "pdf", "png"))


def intrinsic(source, out):
    rows = pq.read_table(source / "positions.parquet").to_pylist()
    density = defaultdict(list)
    ranks = defaultdict(list)
    for row in rows:
        if row["signed"] is None or row["policy"] != "quartile":
            continue
        family, ref = row["tokenizer"], row["reference"]
        coordinate, _, scale_kind = ref.partition("_")
        length = row[f"{coordinate}_distance"]
        local = row["token_distance"] / length
        residual = length * (local - 1 / row["scale"])
        np.testing.assert_allclose(residual, row["signed"], atol=1e-9)
        if scale_kind == "specific":
            density[family, coordinate, row["domain"]].append((row["token_distance"], length, residual))
        ranks[(family, ref)].append(abs(residual))
    groups = defaultdict(list)
    for (family, ref), values in sorted(ranks.items()):
        groups[family].append((ref, float(np.mean(values)), len(values)))
    plot(out, "calibration-sensitivity", groups, "Mean absolute discrepancy")
    with (out / "local-density.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family", "coordinate", "domain", "intervals", "interval_tokens_per_unit", "mean_signed"])
        for (family, coord, domain), values in sorted(density.items()):
            writer.writerow([family, coord, domain, len(values),
                             sum(v[0] for v in values) / sum(v[1] for v in values), np.mean([v[2] for v in values])])
    for chart in ("discrepancy", "distance", "anchor-fragmentation", "frequency"):
        series = defaultdict(list)
        with (source / f"{chart}.csv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                x = row["x"] if chart == "discrepancy" else int(row["x"])
                series[row["series"]].append((x, float(row["value"]), int(row["count"])))
        plot(out, chart, series, "Mean circular discrepancy" if chart == "frequency" else "Mean absolute discrepancy",
             line=chart != "discrepancy")


def experiments(runs, out):
    history, valid, test, efficient = {}, [], defaultdict(list), []
    retrieval = {}
    artifacts = {}
    for path in sorted(runs.glob("*/run.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if not r["complete"]:
            continue
        label = path.parent.name
        artifacts[label] = {"run_sha256": sha256_file(path), "checkpoint_sha256": r["checkpoint_sha256"],
                            "config": r["identity"]}
        history[label] = [(h["step"], h["nats"] / h["tokens"], h["tokens"]) for h in r["history"]]
        efficient.append((label, r["tokens_per_second"], r["tokens"]))
        if "validation" in r:
            valid.append((label, r["validation"]["all"]["bpb"], r["validation"]["all"]["bytes"]))
        evaluation = path.parent / "eval" / "evaluation.json"
        if evaluation.exists():
            e = json.loads(evaluation.read_text(encoding="utf-8"))
            result = evaluation.with_name("retrieval.parquet")
            if e["checkpoint_sha256"] != r["checkpoint_sha256"] or sha256_file(result) != e["retrieval_sha256"]:
                raise ValueError("evaluation artifact hash mismatch")
            retrieval[label] = (
                r, e, pq.read_table(result).to_pylist(),
            )
            for domain, score in e["test"].items():
                if domain != "all":
                    test[label].append((domain, score["bpb"], score["bytes"]))
    plot(out, "training-nll", history, "Training nats per target token", True)
    plot(out, "validation-bpb", {"run": valid} if valid else {}, "Validation BPB")
    plot(out, "test-bpb-domain", test, "Test BPB")
    plot(out, "efficiency", {"run": efficient} if efficient else {}, "Optimizer tokens/s")
    if retrieval:
        for key, width in (("prompt_tokens", 32), ("anchor_distance", 64), ("raw_chars", 64),
                           ("tokens_per_char", 0.1)):
            series = defaultdict(list)
            for label, (_, _, rows) in retrieval.items():
                bins = defaultdict(list)
                for row in rows:
                    if row["common_fit"]:
                        bins[round((row[key] // width) * width, 3)].append(row["exact_match"])
                series[label] = [(x, float(np.mean(v)), len(v)) for x, v in sorted(bins.items())]
            plot(out, f"retrieval-{key}", series, "Common-fit exact match", True)
        tradeoff = {
            label: [(r["tokens_per_second"], e["retrieval"]["common_fit"]["exact_match"],
                     e["retrieval"]["common_fit"]["count"])] for label, (r, e, _) in retrieval.items()
        }
        plot(out, "accuracy-efficiency", tradeoff, "Common-fit exact match")
        compare(retrieval, out)
    atomic_json(out / "figure-provenance.json", artifacts)


def compare(retrieval, out):
    runs = {}
    for report, results, rows in retrieval.values():
        src = report["identity"]
        runs[src["family"], src["seed"], src["model"]["mode"]] = (results, rows)
    deltas = defaultdict(list)
    conditional = {}
    for (family, seed, mode), (result, rows) in sorted(runs.items()):
        if mode != "character":
            continue
        for baseline in ("standard", "rescaled"):
            if (family, seed, baseline) not in runs:
                continue
            other, controls = runs[family, seed, baseline]
            key = f"{family}:{baseline}"
            for metric, value in (
                ("bpb", result["test"]["all"]["bpb"] - other["test"]["all"]["bpb"]),
                ("exact", result["retrieval"]["common_fit"]["exact_match"]
                 - other["retrieval"]["common_fit"]["exact_match"]),
            ):
                deltas[f"{key}:{metric}"].append(value)
            conditional[f"{key}:{seed}"] = paired_bootstrap(controls, rows, "exact_match")
    effects = {key: seed_effect(values) for key, values in deltas.items()}
    pvals = holm({k: r["p"] for k, r in effects.items() if r["p"] is not None})
    for key, value in pvals.items():
        effects[key]["holm_p"] = value
    atomic_json(out / "paired-statistics.json", {
        "seed_level": effects, "conditional_pair_bootstrap": conditional,
    })
    intervals = defaultdict(list)
    for key, effect in conditional.items():
        intervals["lower"].append((key, effect["ci95"][0], effect["pairs"]))
        intervals["estimate"].append((key, effect["delta"], effect["pairs"]))
        intervals["upper"].append((key, effect["ci95"][1], effect["pairs"]))
    plot(out, "retrieval-conditional-ci", intervals, "Paired exact-match difference")
    variability = defaultdict(list)
    for (family, seed, mode), (results, _) in sorted(runs.items()):
        variability[f"{family}/{mode}"].append((seed, results["test"]["all"]["bpb"], 1))
    plot(out, "seed-variation", variability, "Test BPB")
    effects_plot = [
        (key, value["dz"], value["paired_seeds"]) for key, value in effects.items() if value["dz"] is not None
    ]
    plot(out, "paired-effect-sizes", {"paired dz": effects_plot} if effects_plot else {}, "Paired standardized effect")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--intrinsic", type=Path)
    parser.add_argument("--runs", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.intrinsic:
        intrinsic(args.intrinsic, args.output)
    if args.runs:
        experiments(args.runs, args.output)
