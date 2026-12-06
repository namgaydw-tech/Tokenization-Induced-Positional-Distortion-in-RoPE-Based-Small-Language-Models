"""Render publication figures from verified summaries and a labelled conceptual schematic."""

import argparse
import shutil
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from phase8_audit import P7, SC, rows

from rope_research.phase6_audit import csv_table

BLUE, ORANGE, GREEN = "#0072B2", "#B54B0B", "#007E64"
FAMILIES = {"bpe": "BPE", "unigram": "Unigram", "wordpiece_reversible": "Rev. WordPiece"}


def save(fig, output, name):
    for extension in ("svg", "pdf", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=300)
    plt.close(fig)


def schematic(output):
    fig, ax = plt.subplots(figsize=(6, 1.75), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    items = [
        (.10, .64, "Token IDs\n(prefix)"), (.34, .64, "ID-to-byte map\nUTF-8 state"),
        (.60, .64, "Code-point start\n÷ training scale"), (.86, .64, "Rotate Q and K\nthen causal attention"),
        (.34, .19, "Token ordinal"), (.60, .19, "Identity or ÷ global scale"),
    ]
    for x, y, label in items:
        ax.text(x, y, label, va="center", ha="center", fontsize=8,
                bbox={"facecolor": "#E9F3FA", "edgecolor": BLUE, "boxstyle": "round,pad=.35"})
    for a, b in [((.175, .64), (.25, .64)), ((.432, .64), (.505, .64)),
                 ((.693, .64), (.744, .64)), ((.419, .19), (.47, .19)),
                 ((.725, .19), (.86, .48)), ((.10, .49), (.26, .22))]:
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "lw": 1})
    save(fig, output, "architecture")
    offsets = [
        {"step": i, "piece": piece, "standard": i, "character": count / 2}
        for i, (piece, count) in enumerate(zip(("A", "C3", "A9", "B", "EOS"), (0, 1, 1, 2, 3), strict=True))
    ]
    csv_table(output / "coordinates-example.csv", offsets)
    fig, ax = plt.subplots(figsize=(5.8, 2.2), layout="constrained")
    for key, label, color, marker in (("standard", "Token ordinal", BLUE, "o"),
                                      ("character", "CA-RoPE, s = 2 (illustrative)", ORANGE, "s")):
        ax.plot([r["step"] for r in offsets], [r[key] for r in offsets], label=label, color=color, marker=marker)
    ax.set(xticks=range(5), xticklabels=["A", "0xC3", "0xA9", "B", "EOS"],
           xlabel="Illustrative token byte piece", ylabel="Rotary coordinate")
    ax.legend(frameon=False)
    save(fig, output, "coordinates")


def calibration(output):
    ranked = rows(SC / "phase-ranking.csv")
    cohort = [r for r in ranked if r["cohort"] == "large_validation" and r["fit_scale"] == "large"
              and r["axis"] == "character" and r["vocab"] == "8192" and r["family"] in FAMILIES]
    if len(cohort) != 6:
        raise ValueError(f"expected six calibration measurements, found {len(cohort)}")
    csv_table(output / "calibration.csv", cohort)
    fig, ax = plt.subplots(figsize=(5.8, 2.5), layout="constrained")
    for (family, label), color, marker in zip(FAMILIES.items(), (BLUE, ORANGE, GREEN), "os^", strict=True):
        selected = {r["calibration"]: float(r["mean_phase"]) for r in cohort if r["family"] == family}
        ax.plot([0, 1], [selected["specific"], selected["shared"]], label=label, color=color, marker=marker)
    ax.set(xticks=[0, 1], xticklabels=["Family-specific", "Shared"], xlim=(-.13, 1.13),
           ylabel="Mean circular phase discrepancy")
    ax.legend(frameon=False, fontsize=8)
    save(fig, output, "calibration")


def predictive(output):
    contrasts = [r for r in rows(P7 / "regime-summary.csv") if r["metric"] == "bpb_byte_weighted"]
    csv_table(output / "regimes.csv", contrasts)
    fig, ax = plt.subplots(figsize=(5.8, 2.8), layout="constrained")
    for index, row in enumerate(contrasts):
        l, r = (float(row[k]) for k in ("exposure_mean", "compute_mean"))
        ax.plot([l, r], [index, index], color="#9EA6AC", lw=1)
        ax.scatter(l, index + .065, color=BLUE, marker="o", label="Exposure matched" if index == 0 else None)
        ax.scatter(r, index - .065, color=ORANGE, marker="s", label="Compute matched" if index == 0 else None)
    ax.axvline(0, color=".4", lw=.7)
    ax.set(yticks=range(len(contrasts)),
           yticklabels=[f'{FAMILIES[r["family"]]} / {r["baseline"]}' for r in contrasts],
           xlabel="CA minus comparator (BPB)", xlim=(-.025, .002))
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, output, "regimes")

    domains = ("natural", "code", "science", "math", "logs")
    combined = []
    for regime in ("exposure", "compute", "independent"):
        ledger = rows(P7 / f"{regime}-verified-runs.csv")
        by_key = {(r["seed"], r["family"], r["mode"]): r for r in ledger}
        for domain in domains:
            for comparator in ("standard", "rescaled"):
                effects = [
                    float(r[f"bpb_{domain}"]) - float(by_key[s, f, comparator][f"bpb_{domain}"])
                    for (s, f, mode), r in by_key.items() if mode == "character"
                ]
                combined.append({"regime": regime, "domain": domain, "comparator": comparator,
                                 "mean_bpb_delta": fmean(effects), "pairs": len(effects)})
    csv_table(output / "domain-effects.csv", combined)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6, 2.8), layout="constrained")
    for ax, baseline in zip(axes, ("standard", "rescaled"), strict=True):
        ax.set(title=f"CA vs. {baseline}", xlabel="BPB difference",
               yticks=range(len(domains)), yticklabels=[d.title() for d in domains])
        ax.axvline(0, color=".4", lw=.8)
        for i, (regime, color, marker, label) in enumerate(zip(
            ("exposure", "compute", "independent"), (BLUE, ORANGE, GREEN), "os^",
            ("Exposure", "Compute", "Replication"), strict=True,
        )):
            data = [r for r in combined if r["regime"] == regime and r["comparator"] == baseline]
            ax.scatter([r["mean_bpb_delta"] for r in data],
                       [j + (i - 1) * .19 for j in range(len(domains))],
                       c=color, marker=marker, label=label, s=20)
        ax.set(xlim=(-.35, .025))
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False, loc="upper left", fontsize=7)
    save(fig, output, "domain-effects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    schematic(args.output)
    calibration(args.output)
    predictive(args.output)
    for directory, names in (
        (P7, ("replication-primary-intervals", "context-length-ablation", "log-system-sensitivity",
              "retrieval-learning", "resource-quality")),
        (SC, ("vocabulary-rank", "corpus-scale", "domain-sensitivity", "reconstruction",
              "fresh-fit-repeatability", "local-fragmentation")),
    ):
        for name in names:
            for ext in ("svg", "pdf", "png", "csv"):
                source = directory / "figures" / f"{name}.{ext}"
                if source.is_file():
                    shutil.copyfile(source, args.output / source.name)


if __name__ == "__main__":
    main()
