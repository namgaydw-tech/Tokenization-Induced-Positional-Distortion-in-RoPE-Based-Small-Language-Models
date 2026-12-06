"""Package aggregate Phase VII evidence after the ordered GPU workflow."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import fmean

from PIL import Image

from rope_research.data.download import sha256_file
from rope_research.phase5_data import atomic_json
from rope_research.phase6_audit import csv_table, read, require
from rope_research.phase7_analysis import DOMAINS, FAMILIES, REFERENCE_CAP


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compute_figures(root):
    from matplotlib import pyplot as plt

    analysis = root / "analysis"
    output = analysis / "summary-figures"
    output.mkdir(exist_ok=True)
    labels = dict(zip(FAMILIES, ("BPE", "Reversible WordPiece", "Unigram"), strict=True))
    colors = {"standard": "#314B70", "character": "#B64631", "rescaled": "#18796D"}
    modes = {"standard": "Standard", "character": "CA-RoPE", "rescaled": "Rescaled"}
    points = []
    for regime in ("exposure", "compute"):
        audit = read(analysis / regime / "verification.json")
        rows = csv_rows(analysis / regime / "verified-runs.csv")
        require(len(rows) == audit["complete"] == 27 and not audit["pending"], f"{regime}: incomplete")
        points.extend({"regime": regime, "tokenizer": row["family"], "mode": row["mode"],
                       "seed": row["seed"], "training_megabytes": float(row["bytes"]) / 1e6,
                       "test_bpb": float(row["bpb_byte_weighted"])} for row in rows)
    fig, axes = plt.subplots(1, len(FAMILIES), sharey=True, figsize=(9.2, 3.55), layout="constrained")
    for ax, family in zip(axes, FAMILIES, strict=True):
        for mode, color in colors.items():
            for regime, marker in (("exposure", "o"), ("compute", "s")):
                selected = [r for r in points if (r["tokenizer"], r["mode"], r["regime"]) == (family, mode, regime)]
                ax.scatter([r["training_megabytes"] for r in selected], [r["test_bpb"] for r in selected],
                           color=color, marker=marker, alpha=0.80, edgecolors="white", linewidths=0.3,
                           label=f"{modes[mode]} · {regime}")
        ax.set_title(labels[family], loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="y", color="#dfe5eb", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Byte-weighted test BPB")
    fig.supxlabel("Actual raw training exposure (decimal MB)", fontsize=10)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncols=3, fontsize=8, frameon=False)
    fig.savefig(output / "resource-quality.pdf")
    fig.savefig(output / "resource-quality.svg")
    fig.savefig(output / "resource-quality.png", dpi=300)
    plt.close(fig)
    csv_table(output / "resource-quality.csv", points)


def report(root, release):
    analysis = root / "analysis"
    regimes = {}
    ledger = []
    for label, folder, count in (("Exposure", "exposure", 27), ("Compute", "compute", 27),
                                 ("Independent", "independent", 45)):
        state = read(analysis / folder / "verification.json")
        rows = csv_rows(analysis / folder / "verified-runs.csv")
        require(state["complete"] == len(rows) == count and not state["pending"],
                f"{label} lacks a complete audited matrix")
        regimes[label] = state
        ledger.extend({"regime": label, **r} for r in rows)
    registration = read(root / "replication-registration.json")
    require(registration["planned_runs"] == 45, "missing registration")
    exact = read(analysis / "independent/replication-primary.json")
    paired = [r for r in csv_rows(analysis / "regime-summary.csv") if r["metric"] == "bpb_byte_weighted"]
    log = csv_rows(root / "logs/log-sensitivity.csv")
    retrieval = read(root / "retrieval/results.json")
    context = [r for r in csv_rows(root / "context/context.csv") if r["density_group"] == "all"]
    shape = csv_rows(analysis / "compute-shapes/index.csv")
    require(len(paired) == 6 and len(shape) == 27 and len(log) == 12
            and len(retrieval["runs"]) == 6 and len(context) == 9, "missing audited follow-up cells")
    require(all(int(r["cap"]) == REFERENCE_CAP for r in shape), "wrong compute cap")
    timings = {label: {"optimizer_minutes": state["optimizer_seconds"] / 60,
                       "last_segment_train_wall_minutes": state["last_segment_wall_seconds"] / 60,
                       "end_to_end_wall_minutes": None} for label, state in regimes.items()}
    if (root / "compute-wall.json").is_file():
        wall = read(root / "compute-wall.json")
        start, end = (datetime.fromisoformat(wall[field]) for field in ("start", "end"))
        timings["Compute"]["end_to_end_wall_minutes"] = (end - start).total_seconds() / 60
        if (root / "compute-first-segment.json").is_file():
            earlier = read(root / "compute-first-segment.json")
            first, stopped = (datetime.fromisoformat(earlier[field]) for field in ("start", "end"))
            timings["Compute"]["end_to_end_wall_minutes"] += (stopped - first).total_seconds() / 60
            timings["Compute"]["offline_gap_minutes"] = (start - stopped).total_seconds() / 60
    stages = [json.loads(line) for line in (root / "stages.jsonl").read_text().splitlines() if line]
    intervals = {}
    for row in stages:
        intervals.setdefault(row["stage"], {})[row["event"]] = datetime.fromisoformat(row["time"])
    if pair := intervals.get("independent-replication"):
        timings["Independent"]["end_to_end_wall_minutes"] = (pair["end"] - pair["start"]).total_seconds() / 60

    md = ["# Phase VII scientific validation", "", "## Audited completion", "",
          "| Regime | Bundles | Raw bytes | Optimizer updates | Optimizer min | Queue wall min |",
          "|---|---:|---:|---:|---:|---:|"]
    for label, state in regimes.items():
        time = timings[label]
        wall = time["end_to_end_wall_minutes"]
        wall_label = f"{wall:.2f}" if wall is not None else "Unobserved"
        md.append(f"| {label} | {state['complete']} | {state['bytes']:,} | {state['steps']:,} | "
                  f"{time['optimizer_minutes']:.2f} | {wall_label} |")
    if gap := timings["Compute"].get("offline_gap_minutes"):
        md.extend(["", (f"Compute queue wall time sums the observed queue segments and excludes a "
                        f"{gap:.2f}-minute gap between the original stop and recovery.")])
    md.extend(["", ("Queue wall time includes evaluation and startup. The original resumed queue's "
               "optimizer history is complete, but one pre-restart wall segment is unavailable."), "",
               "## Byte-weighted comparisons", "",
               ("Negative CA-minus-control BPB favours CA-RoPE. The original and compute-matched "
               "three-seed comparisons are directional evidence. The padded-shape FLOP cap includes "
               "dense parameter and attention terms and excludes optimizer arithmetic. It was "
               "replayed against the next excluded update for every run."), "",
               "| Tokenizer | Comparator | Exposure delta | Compute delta | Compute − exposure delta |",
               "|---|---|---:|---:|---:|"])
    for r in paired:
        md.append(f"| {r['family']} | {r['baseline']} | {float(r['exposure_mean']):+.4f} | "
                  f"{float(r['compute_mean']):+.4f} | {float(r['difference_mean']):+.4f} |")
    md.extend(["", "## Independent replication", "",
               "| Comparator | Mean delta | Seed SD | Nominal 95% t interval | Exact lower p | Fixed-sequence p |",
               "|---|---:|---:|---|---:|---:|"])
    for mode, r in exact["independent"].items():
        low, high = r["nominal_t_ci95"]
        md.append(f"| {mode} | {r['mean']:+.4f} | {r['sd']:.4f} | [{low:+.4f}, {high:+.4f}] | "
                  f"{r['p_exact_lower']:.5f} | {r['p_fixed_sequence']:.5f} |")
    md.extend(["", ("The confirmatory tests treat each training seed as one paired block and average "
               "the three tokenizer-specific effects inside the block. Five paired blocks give "
               "limited exact-test resolution. The eight-seed summary is descriptive."), "",
               "## Per-domain CA-minus-standard BPB", "",
               "| Regime | Natural | Code | Science | Logs | Math |", "|---|---:|---:|---:|---:|---:|"])
    for label in regimes:
        sub = {(r["seed"], r["family"], r["mode"]): r for r in ledger if r["regime"] == label}
        row = []
        for domain in DOMAINS:
            diffs = [float(sub[s, f, "character"][f"bpb_{domain}"]) -
                     float(sub[s, f, "standard"][f"bpb_{domain}"])
                     for s, f, mode in sub if mode == "standard"]
            row.append(f"{fmean(diffs):+.4f}")
        md.append(f"| {label} | {' | '.join(row)} |")
    md.extend(["", "## Log-system sensitivity", "",
               ("HDFS validation and test hold out event templates and sessions. Linux and OpenSSH "
               "remain distinct source-system evaluations. The log-only BPE follow-up uses one "
               "seed and a fresh tokenizer. HDFS timestamps and IP addresses are absent from the "
               "approved artifact. The study jointly changes source, field availability and templates."), "",
               "| Split | Standard BPB | CA BPB | Rescaled BPB | CA change vs. standard |",
               "|---|---:|---:|---:|---:|"])
    for split in ("validation", "test", "cross_linux", "cross_openssh"):
        group = {r["mode"]: float(r["bpb"]) for r in log if r["split"] == split}
        change = group["character"] / group["standard"] - 1
        md.append(f"| {split} | {group['standard']:.4f} | {group['character']:.4f} | "
                  f"{group['rescaled']:.4f} | {change:+.2%} |")
    md.extend(["", "## Short retrieval positive control", "",
               ("The practice-validation gate is 80% candidate accuracy. Chance and majority choice "
               "are both 25%. A prompt-reading oracle recovers every answer. One-token candidates eliminate "
               "candidate token-count variation. Greedy match requires the answer followed by EOS. "
               "These results apply to short prompts with the controlled fact grammar."), "",
               "| Mode | Objective | Candidate | Greedy + EOS | Gate |", "|---|---|---:|---:|---|"])
    for r in retrieval["runs"]:
        md.append(f"| {r['architecture']['mode']} | {r['objective']} | {r['candidate']:.2%} | "
                  f"{r['greedy_eos_exact']:.2%} | {'Pass' if r['pass_candidate_gate'] else 'Below gate'} |")
    md.extend(["", "## Bounded context ablation", "",
               "| Token cap | Mode | Validation BPB | Mean prior code-point span | Peak MiB | Tokens/s |",
               "|---:|---|---:|---:|---:|---:|"])
    for r in context:
        md.append(f"| {r['context']} | {r['mode']} | {float(r['validation_bpb']):.4f} | "
                  f"{float(r['mean_prior_codepoint_start_span']):.1f} | {float(r['peak_mib']):.1f} | "
                  f"{float(r['tokens_per_second']):.0f} |")
    md.extend(["", "## Local fragmentation and held-domain prediction", "",
               ("Negative change in held-domain MSE favours adding the local residual to the global "
               "mismatch predictor. This is an exploratory association across five domains. "
               "The training-seed SD captures some model variation and does not quantify corpus transfer."), "",
               "| Regime | Coordinates | Code excluded | MSE change | Training-seed SD |",
               "|---|---|---|---:|---:|"])
    for r in csv_rows(analysis / "geometry-association.csv"):
        md.append(f"| {r['regime']} | {r['coordinates']} | {r['excluded_code']} | "
                  f"{float(r['mean_mse_change']):+.3g} | {float(r['seed_sd']):.3g} |")
    md.extend(["", "## Limits", "",
               ("Code contributes 52.15% of primary test bytes. Macro and no-code measures change the "
               "domain weights and accompany the primary analysis. The FLOP cap is a proxy and small "
               "sequential timing effects are specific to this machine. Absolute position agreement "
               "does not measure semantic similarity. Neither the core matrices nor the positive control "
               "establish transfer to long-distance retrieval."), ""])

    release.mkdir(parents=True, exist_ok=True)
    (release / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    csv_table(release / "verified-runs.csv", ledger)
    atomic_json(release / "verification.json", {"regimes": regimes, "minutes": timings,
                                               "replication_registration": registration})
    return exact, paired, log, retrieval, context


def figures(root, release):
    phase5 = root.parent / "phase5"
    paths = (root / "exposure-audit", phase5 / "geometry", root / "analysis", root / "logs",
             root / "retrieval", root / "context")
    rows = []
    for directory in paths:
        for vector in sorted(directory.rglob("*.svg")):
            pdf = vector.with_suffix(".pdf")
            png = vector.with_suffix(".png")
            source = vector.with_suffix(".csv")
            if vector.name == "paired-bpb-intervals.svg":
                source = vector.with_name("seed-contrasts.csv")
            require(pdf.is_file() and png.is_file() and source.is_file(), f"incomplete figure {vector.name}")
            require(pdf.read_bytes().startswith(b"%PDF") and "<svg" in vector.read_text(encoding="utf-8"),
                    f"invalid vector export {vector}")
            with Image.open(png) as raster:
                dpi = raster.info.get("dpi", ())
                require(len(dpi) == 2 and all(abs(value - 300) < 0.05 for value in dpi),
                        f"{png}: expected 300 DPI")
            paths_with_data = (("svg", vector), ("pdf", pdf), ("png", png), ("data", source))
            rows.append({kind: path.relative_to(root.parent).as_posix() for kind, path in paths_with_data})
            for kind, path in paths_with_data:
                rows[-1][f"{kind}_sha256"] = sha256_file(path)
    require(bool(rows), "no verified figures")
    csv_table(release / "figures.csv", rows)


def latex(path, exact, paired, log, retrieval, context):
    families = dict(zip(FAMILIES, ("BPE", "Reversible WordPiece", "Unigram"), strict=True))
    lines = [r"\section{Compute-matched and independent validation}",
         r"Each compute run stayed below the reference cap of $2.3209\times10^{14}$ padded-shape proxy FLOPs.",
         "An independent replay checks every executed length and the first update beyond the cap.",
         r"\begin{center}\small\begin{tabular}{llrr}",
         r"\toprule Tokenizer & Comparator & Exposure $\Delta$BPB & Compute $\Delta$BPB \\ \midrule"]
    for r in paired:
        lines.append(f"{families[r['family']]} & {r['baseline']} & {float(r['exposure_mean']):+.4f} & "
                 f"{float(r['compute_mean']):+.4f}" + r" \\")
    lines.append(r"\bottomrule\end{tabular}\end{center}")
    lines.append("Negative differences favour CA-RoPE. Each row averages three paired seeds. "
             "These comparisons remain exploratory.")
    for baseline, r in exact["independent"].items():
        lo, hi = r["nominal_t_ci95"]
        lines.append(f"The five-seed independent contrast against {baseline} was {r['mean']:+.4f} BPB "
                 rf"(nominal 95\% t interval [{lo:+.4f}, {hi:+.4f}], "
                 f"fixed-sequence exact $p={r['p_fixed_sequence']:.5f}$).")
    lines.extend([r"\section{Bounded follow-up experiments}",
              ("The log-only comparison held out HDFS event templates and sessions. It also evaluated "
              "the distinct Linux and OpenSSH systems. The follow-up used one training seed.")])
    for split in ("test", "cross_linux", "cross_openssh"):
        vals = {r["mode"]: float(r["bpb"]) for r in log if r["split"] == split}
        lines.append(f"The {split.replace('_', ' ')} CA-minus-standard difference was "
                 f"{vals['character']-vals['standard']:+.4f} BPB.")
    lo, hi = (select(r["candidate"] for r in retrieval["runs"]) * 100 for select in (min, max))
    passes = sum(r["pass_candidate_gate"] for r in retrieval["runs"])
    lines.append(rf"Short practice-validation candidate accuracy ranged from {lo:.2f}\% to {hi:.2f}\%. "
             rf"{passes} of six runs reached the 80\% engineering gate. This measures a short, "
             "balanced two-fact task. The original benchmark results remain separate.")
    spans = {r["context"]: float(r["mean_prior_codepoint_start_span"]) for r in context}
    lines.append(f"Across the 128-, 256- and 512-token BPE caps, the mean prior code-point spans were "
             f"{spans['128']:.1f} to {spans['256']:.1f} to {spans['512']:.1f}. "
             "The ablation matched raw targets and used one seed.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--release", type=Path)
    cli.add_argument("--latex", type=Path)
    cli.add_argument("--compute-only", action="store_true")
    args = cli.parse_args()
    if not args.compute_only and not (args.release and args.latex):
        cli.error("the complete export requires --release and --latex")
    compute_figures(args.root)
    if not args.compute_only:
        outputs = report(args.root, args.release)
        figures(args.root, args.release)
        latex(args.latex, *outputs)
