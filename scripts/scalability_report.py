"""Summarize measured tokenizer interactions and render vector figures."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rope_research.data.download import sha256_file
from rope_research.data.scalability import write_json

LABELS = {"bpe": "BPE", "unigram": "Unigram", "wordpiece_reversible": "Reversible WordPiece",
          "wordpiece": "Canonical WordPiece"}
BASE = ["cohort", "fit_scale", "vocab", "family", "axis", "calibration"]


def grouped(geometry, fields):
    return (geometry.groupby(fields, sort=True, observed=True)
            .agg(pairs=("id", "size"), mean_abs=("absolute_discrepancy", "mean"), mean_phase=("phase", "mean"),
                 lossless_fraction=("lossless", "mean"), mean_local_density_residual=("local_density_residual", "mean"))
            .reset_index())


def bootstrap(geometry):
    relevant = geometry[(geometry.axis == "character") & geometry.family.isin(["unigram", "bpe"])]
    pairs = relevant.pivot(index=["cohort", "fit_scale", "vocab", "calibration", "domain", "group", "id"],
                           columns="family", values="phase").dropna().reset_index()
    pairs["delta"] = pairs["unigram"] - pairs["bpe"]
    rng = np.random.default_rng(20271206)
    results = []
    for keys, frame in pairs.groupby(["cohort", "fit_scale", "vocab", "calibration", "domain"], sort=True):
        clusters = frame.groupby("group")["delta"].agg(["sum", "size"]).to_numpy()
        n = len(clusters)
        draws = rng.integers(0, n, size=(2000, n))
        aggregated = clusters[draws].sum(axis=1)
        lower, upper = np.quantile(aggregated[:, 0] / aggregated[:, 1], [0.025, 0.975]) if n > 1 else (None, None)
        results.append(dict(zip(("cohort", "fit_scale", "vocab", "calibration", "domain"), keys, strict=True))
                       | {"documents": len(frame), "groups": n, "estimate_unigram_minus_bpe": frame.delta.mean(),
                          "lower_95": lower, "upper_95": upper})
    return pd.DataFrame(results)


def save_plot(fig, output, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(output / f"{name}.{ext}", dpi=300)


def figures(output, means, domain, coverage, repeats, local):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    color = dict(zip(LABELS, ("#245685", "#bf5237", "#178374", "#6c6776"), strict=True))
    current = means[(means.cohort == "large_validation") & (means.axis == "character")
                    & (means.family != "wordpiece")]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.7), layout="constrained", sharey=True)
    for ax, calibration in zip(axes, ("specific", "shared"), strict=True):
        for family, frame in current[current.calibration == calibration].groupby("family", sort=False):
            ax.plot(frame.vocab, frame.mean_phase, marker="o", label=LABELS[family], color=color[family])
        ax.set(xscale="log", xticks=[1024, 2048, 4096, 8192, 16384],
               xticklabels=["1k", "2k", "4k", "8k", "16k"], title=calibration.title() + " calibration",
               xlabel="Vocabulary size")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Mean circular phase discrepancy")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=3, frameon=False)
    save_plot(fig, output, "vocabulary-rank")
    plt.close(fig)

    selected = domain[(domain.cohort == "large_validation") & (domain.axis == "character")
                      & (domain.family != "wordpiece") & (domain.calibration == "specific")]
    names = sorted(selected.domain.unique())
    fig, axes = plt.subplots(1, len(names), figsize=(13, 3.7), layout="constrained", sharey=True)
    for ax, name in zip(axes, names, strict=True):
        for family, frame in selected[selected.domain == name].groupby("family", sort=False):
            ax.plot(frame.vocab, frame.mean_phase, marker="o", color=color[family], label=LABELS[family])
        ax.set(xscale="log", xticks=[1024, 4096, 16384], xticklabels=["1k", "4k", "16k"], title=name.title())
    axes[0].set_ylabel("Mean circular phase discrepancy")
    fig.supxlabel("Vocabulary size")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    save_plot(fig, output, "domain-sensitivity")
    plt.close(fig)

    matched = means[(means.cohort == "matched_pilot_validation") & (means.axis == "character")
                    & (means.calibration == "specific") & (means.family != "wordpiece")]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for (family, size), frame in matched.groupby(["family", "fit_scale"], sort=True):
        ax.plot(frame.vocab, frame.mean_phase, color=color[family], marker="o",
                linestyle="--" if size == "pilot" else "-", label=f"{LABELS[family]} / {size}")
    ax.set(xscale="log", xticks=[1024, 2048, 4096, 8192, 16384], xticklabels=["1k", "2k", "4k", "8k", "16k"],
           xlabel="Vocabulary size on matched pilot validation text", ylabel="Mean circular phase discrepancy")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=3, frameon=False, fontsize=8)
    save_plot(fig, output, "corpus-scale")
    plt.close(fig)

    selected = coverage[(coverage.cohort == "large_validation") & (coverage.domain == "all")]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for family, frame in selected.groupby("family", sort=True):
        ax.plot(frame.vocab, frame.lossless / frame.documents, marker="o", color=color[family], label=LABELS[family])
    ax.set(xscale="log", xticks=[1024, 2048, 4096, 8192, 16384], xticklabels=["1k", "2k", "4k", "8k", "16k"],
           xlabel="Vocabulary size", ylabel="Lossless reconstruction on large validation")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(loc="center right", fontsize=8)
    save_plot(fig, output, "reconstruction")
    plt.close(fig)

    selected = local[(local.cohort == "large_validation") & (local.axis == "character")
                     & (local.calibration == "specific") & (local.vocab == 8192) & (local.family != "wordpiece")]
    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for family, frame in selected.groupby("family", sort=True):
        ax.plot(frame.local_deviation.astype(str), frame.mean_phase, marker="o",
                color=color[family], label=LABELS[family])
    ax.set(xlabel="Absolute local rate deviation (tokens per code point)", ylabel="Mean circular phase discrepancy")
    ax.legend(loc="best", fontsize=8)
    save_plot(fig, output, "local-fragmentation")
    plt.close(fig)

    if repeats:
        fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
        y = np.arange(len(repeats))
        for offset, field, label in ((-0.17, "same_tokens_and_offsets", "Same tokens and offsets"),
                                     (0.17, "same_token_ids", "Same token IDs")):
            ax.barh(y + offset, [r[field] / r["validation_rows"] for r in repeats], height=0.29, label=label)
        ax.set(yticks=y, yticklabels=[LABELS[r["family"]] for r in repeats],
               xlabel="Validation documents reproduced in a fresh 1,024-entry fit")
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2, frameon=False, fontsize=8)
        save_plot(fig, output, "fresh-fit-repeatability")
        plt.close(fig)


def report(root, output):
    output.mkdir(parents=True, exist_ok=True)
    measurements = json.loads((root / "measurements.json").read_text(encoding="utf-8"))
    for name, digest in measurements["sha256"].items():
        if digest != sha256_file(root / name):
            raise ValueError(f"measured input changed: {name}")
    geometry = pd.read_parquet(root / "geometry.parquet")
    coverage = pd.read_parquet(root / "coverage.parquet")
    means = grouped(geometry, BASE)
    domain = grouped(geometry, [*BASE, "domain"])
    interaction = grouped(geometry, [*BASE, "domain", "fragmentation_bin", "distance_bin"])
    geometry["local_deviation"] = pd.cut(
        geometry.local_density_residual.abs(), [0, 0.025, 0.05, 0.10, 0.20, float("inf")],
        labels=["0–0.025", "0.025–0.05", "0.05–0.10", "0.10–0.20", ">0.20"], include_lowest=True,
    )
    local = grouped(geometry, [*BASE, "local_deviation"])
    local_interaction = grouped(geometry, [*BASE, "domain", "distance_bin", "local_deviation"])
    confidence = bootstrap(geometry)
    ranks = means[means.family != "wordpiece"].copy()
    ranks["rank"] = ranks.groupby([k for k in BASE if k != "family"])["mean_phase"].rank(method="min")
    for name, frame in (("coverage", coverage), ("phase-ranking", ranks), ("domain-phase", domain),
                        ("grouped-interaction", interaction), ("paired-bootstrap", confidence),
                        ("local-rate", local), ("local-rate-interaction", local_interaction)):
        frame.to_csv(output / f"{name}.csv", index=False)
    repeats = measurements["fresh_refits"]
    if repeats:
        with (output / "fresh-fit-repeatability.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(repeats[0]))
            writer.writeheader()
            writer.writerows(repeats)
    figures(output, means, domain, coverage, repeats, local)
    write_json(output / "figure-manifest.json", {
        "source_sha256": measurements["sha256"],
        "figures": {name: {"source_tables": tables, "sha256": {
            suffix: sha256_file(output / f"{name}.{suffix}") for suffix in ("svg", "pdf", "png")}}
            for name, tables in (
                ("vocabulary-rank", ["phase-ranking.csv"]), ("domain-sensitivity", ["domain-phase.csv"]),
                ("corpus-scale", ["phase-ranking.csv"]), ("reconstruction", ["coverage.csv"]),
                ("fresh-fit-repeatability", ["fresh-fit-repeatability.csv"]),
                ("local-fragmentation", ["local-rate.csv", "local-rate-interaction.csv"]),
            ) if (output / f"{name}.pdf").exists()},
        "bootstrap": "2,000 paired source-group resamples within domains; conditional on fitted tokenizers",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.output)
