"""Read-only verification and seed-level analysis of the frozen Phase V matrix."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

import pyarrow.parquet as pq

from rope_research.data.download import sha256_file
from rope_research.phase5_analysis import experiments, holm, plot, seed_effect
from rope_research.phase5_data import atomic_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_table(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def bpb_domains(scores):
    domains = {domain: row for domain, row in scores.items() if domain != "all"}
    total = sum(row["bytes"] for row in domains.values())
    nats = sum(row["nats"] for row in domains.values())
    require(total > 0 and total == scores["all"]["bytes"], "BPB byte totals disagree")
    aggregate = nats / (math.log(2) * total)
    require(math.isclose(aggregate, scores["all"]["bpb"]), "aggregate BPB mismatch")
    result = {domain: row["bpb"] for domain, row in domains.items()}
    result.update(byte_weighted=aggregate, macro=fmean(result.values()))
    noncode = [row for domain, row in domains.items() if domain != "code"]
    if noncode:
        result["without_code"] = sum(row["nats"] for row in noncode) / (
            math.log(2) * sum(row["bytes"] for row in noncode)
        )
    weights = {domain: row["bytes"] / total for domain, row in domains.items()}
    return result, weights


def verify(root, config_path, frozen, fit_path, *, flops=None, candidate_bytes=20_000_000):
    config, queue = read(config_path), read(root / "queue.json")
    fit, test = read(fit_path), read(frozen / "test.json")
    val = read(frozen / "validation.json")
    common = set(fit["common"])
    records, pending = [], []
    require(queue["identity"] == {
        "protocol_sha256": sha256_file(config_path), "fit_sha256": sha256_file(fit_path),
        "corpus_sha256": test["corpus_sha256"], "seeds": config["seeds"], "flops": flops,
        "benchmark_sha256": fit["bench_sha256"],
    }, "frozen queue identity differs")
    exposure = {}
    for seed in config["seeds"]:
        for i, experiment in enumerate(config["run_order"]):
            name = f"{experiment}-s{seed}"
            path = root / name
            rp, ep = path / "run.json", path / "eval/evaluation.json"
            if not ep.is_file() or not rp.is_file():
                pending.append(name)
                continue
            run, evaluation = read(rp), read(ep)
            ident = run["identity"]
            family, mode = config["families"][i % 3], config["modes"][i // 3]
            require(run["complete"] and ident == evaluation["identity"], f"{name}: incomplete or mixed identity")
            require(
                (ident["seed"], ident["family"], ident["model"]["mode"], ident["model"]["context"],
                 ident["micro"], ident["effective"], ident["precision"], ident["bytes_budget"], ident["flop_budget"])
                == (seed, family, mode, config["context"], config["micro"], config["effective_windows"],
                    config["precision"], config["exposure_bytes"] if flops is None else candidate_bytes, flops),
                f"{name}: frozen config mismatch",
            )
            require(
                {key: ident["model"][key] for key in ("vocab", "width", "heads", "layers", "hidden")}
                == {"vocab": 8192, "width": 256, "heads": 4, "layers": 4, "hidden": 1024}
                and math.isfinite(ident["model"]["scale"]) and ident["model"]["scale"] > 0
                and (mode != "standard" or ident["model"]["scale"] == 1),
                f"{name}: model architecture or coordinate scale",
            )
            require(
                ident["corpus_sha256"] == test["corpus_sha256"]
                and ident["tokenizer_sha256"] == test["tokenizers_sha256"][family]
                and ident["train_subset_sha256"] == sha256_file(frozen / "train.json")
                and ident["validation_subset_sha256"] == sha256_file(frozen / "validation.json")
                and evaluation["test_subset_sha256"] == sha256_file(frozen / "test.json")
                and evaluation["fit_sha256"] == sha256_file(fit_path),
                f"{name}: frozen input mismatch",
            )
            ckpt = sha256_file(path / "checkpoint.pt")
            retrieval = path / "eval/retrieval.parquet"
            require(ckpt == run["checkpoint_sha256"] == evaluation["checkpoint_sha256"], f"{name}: checkpoint")
            require(sha256_file(retrieval) == evaluation["retrieval_sha256"], f"{name}: retrieval hash")
            rows = pq.read_table(retrieval).to_pylist()
            ids = [r["sample_id"] for r in rows]
            require(len(ids) == len(set(ids)) and set(ids) == set(fit["fit"][family]), f"{name}: fit")
            paired = [r for r in rows if r["common_fit"]]
            require({r["sample_id"] for r in paired} == common, f"{name}: common fit")
            hist = run["history"]
            require([h["step"] for h in hist] == list(range(1, ident["planned_steps"] + 1)), f"{name}: steps")
            for metric in ("bytes", "tokens", "padding", "carried_tokens", "estimated_flops"):
                require(sum(h[metric] for h in hist) == run[metric], f"{name}: {metric}")
            require(run["parameters"] == 5_245_184, f"{name}: parameters")
            raw_order = (ident["order_sha256"], run["bytes"], {d: r["bytes"] for d, r in
                        run["domain_exposure"].items()})
            if flops is None:
                require(run["bytes"] >= config["exposure_bytes"], f"{name}: byte budget")
                group = seed
            else:
                require(0 < run["estimated_flops"] <= flops, f"{name}: compute budget")
                group = (seed, family)
            require(exposure.setdefault(group, raw_order) == raw_order, f"{name}: exposure mismatch")
            for split, scores, subset in (("test", evaluation["test"], test), ("val", run["validation"], val)):
                scored = {d: row["bytes"] for d, row in scores.items() if d != "all"}
                expect = {d: row["scored_bytes"] for d, row in subset["coverage"].items() if row["scored_bytes"]}
                require(scored == expect, f"{name}: {split} bytes")
            bpb, weights = bpb_domains(evaluation["test"])
            retrieval_metrics = {m: fmean(r[m] for r in paired) for m in
                                 ("candidate_correct", "exact_match", "answer_span_correct")}
            require(all(math.isclose(v, evaluation["retrieval"]["common_fit"][m]) for m, v in
                        retrieval_metrics.items()), f"{name}: retrieval summary")
            records.append({
                "run": name, "seed": seed, "family": family, "mode": mode, "sha256": ckpt,
                "evaluation_sha256": sha256_file(ep), "bytes": run["bytes"], "tokens": run["tokens"],
                "optimizer_seconds": run["seconds"], "last_segment_wall_seconds": run["segment_wall_seconds"],
                "steps": len(hist), "tokens_per_second": run["tokens_per_second"],
                "bytes_per_second": run["bytes_per_second"], "peak_allocated": run["peak_allocated"],
                "peak_reserved": run["peak_reserved"], "flops": run["estimated_flops"],
                "pad_inputs": run["padding"], "repeated_context_inputs": run["carried_tokens"],
                "peak_sampled_temperature": max((h.get("temperature_c", 0) for h in hist), default=0),
                "validation_bpb": run["validation"]["all"]["bpb"],
                **retrieval_metrics, **{f"bpb_{d}": score for d, score in bpb.items()}, "code_share": weights["code"],
            })
    return records, pending


def analyse(records, out, *, regime="Exposure-matched"):
    excluded = {"run", "seed", "family", "mode", "sha256", "evaluation_sha256"}
    metrics = [k for k in records[0] if k not in excluded]
    grouped = defaultdict(dict)
    for r in records:
        grouped[r["family"], r["mode"]][r["seed"]] = r
    summaries, effects = [], []
    for (family, mode), by_seed in sorted(grouped.items()):
        for metric in metrics:
            values = [r[metric] for r in by_seed.values()]
            summaries.append({"family": family, "mode": mode, "metric": metric, "seeds": len(values),
                              "mean": fmean(values), "sd": stdev(values) if len(values) > 1 else None})
        if mode != "character":
            continue
        for baseline in ("standard", "rescaled"):
            control = grouped.get((family, baseline), {})
            seeds = sorted(by_seed.keys() & control.keys())
            for metric in metrics:
                if seeds:
                    diff = [by_seed[s][metric] - control[s][metric] for s in seeds]
                    e = seed_effect(diff)
                    effects.append({"family": family, "baseline": baseline, "metric": metric,
                                    "seeds": len(seeds), "delta": e["mean_difference"], "sd": e["sd"],
                                    "dz": e["dz"], "ci95": e.get("t_ci95"), "p": e["p"], "holm_p": None})
    primary = ("bpb_byte_weighted", "exact_match")
    p = holm({i: r["p"] for i, r in enumerate(effects) if r["p"] is not None and r["metric"] in primary})
    for i, value in p.items():
        effects[i]["holm_p"] = value
    csv_table(out / "seed-means.csv", summaries)
    csv_table(out / "seed-contrasts.csv", effects)
    for kind in ("byte_weighted", "macro", "without_code"):
        plot(out, f"bpb-{kind}", {mode: [(r["family"], r["mean"], r["seeds"]) for r in summaries
                                      if r["mode"] == mode and r["metric"] == f"bpb_{kind}"
                                      ] for mode in ("standard", "character", "rescaled")},
             "Bits per byte")
    forest(out, [r for r in effects if r["metric"] == "bpb_byte_weighted" and r["ci95"]])
    latex_results(records, summaries, out, regime=regime)


def forest(out, effects):
    from matplotlib import pyplot as plt

    if not effects:
        return
    labels = [f"{r['family'].replace('_', ' ')} vs. {r['baseline']}" for r in effects]
    y = list(range(len(effects)))
    estimates = [r["delta"] for r in effects]
    low = [r["delta"] - r["ci95"][0] for r in effects]
    high = [r["ci95"][1] - r["delta"] for r in effects]
    fig, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    ax.axvline(0, color="0.5", linestyle="--", linewidth=1)
    ax.errorbar(estimates, y, xerr=[low, high], fmt="o", capsize=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("CA-RoPE minus baseline test BPB")
    ax.set_title("Paired training-seed estimates with nominal 95% t intervals")
    for extension in ("svg", "pdf", "png"):
        fig.savefig(out / f"paired-bpb-intervals.{extension}", dpi=300)
    plt.close(fig)


def latex_results(records, summaries, out, *, regime="Exposure-matched"):
    labels = {"bpe": "BPE", "wordpiece_reversible": "Reversible WordPiece", "unigram": "Unigram"}
    modes = {"standard": "Standard", "character": "Character-aligned", "rescaled": "Globally rescaled"}
    table = {(r["family"], r["mode"], r["metric"]): r for r in summaries}
    columns = ("bpb_byte_weighted", "bpb_macro", "bpb_without_code", "candidate_correct", "exact_match")
    lines = [
        rf"\section{{{regime} results}}",
        (f"All {len(records)} checkpoints and corresponding held-out evaluations passed the artifact audit. "
        f"The saved optimizer histories account for {sum(r['optimizer_seconds'] for r in records)/3600:.2f} "
        f"GPU hours. Reported variation is across {len({r['seed'] for r in records})} matched training seeds."),
        r"\begin{center}\small\begin{tabular}{llrrrrr}",
        r"\toprule Family & Position & Byte BPB & Macro BPB & No-code BPB & Candidate & Exact \\ \midrule",
    ]
    for family, mode in [(f, m) for f in labels for m in modes]:
        cells = []
        for key in columns:
            row = table[family, mode, key]
            factor = 100 if key in columns[-2:] else 1
            cells.append(f"${factor * row['mean']:.3f}\\pm{factor * row['sd']:.3f}$")
        lines.append(" & ".join([labels[family], modes[mode], *cells]) + r" \\")
    lines.extend([
        r"\bottomrule\end{tabular}\end{center}",
        (f"Code accounts for {100*records[0]['code_share']:.2f}\\% of test bytes. "
        "The macro metric weights domains equally. The no-code sensitivity analysis pools the remaining "
        "domains by byte count. The system-log split uses HDFS for training, Linux for validation "
        "and OpenSSH for testing, so log scores include a system-transfer shift."),
        ("Example-level uncertainty cannot substitute for variation across training seeds. "
         "Confirmatory replication uses its separate predeclared fixed-sequence procedure."),
        "Candidate and exact-match entries are percentages on the common-fit generated prompts.",
    ])
    (out / "results.generated.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    records, pending = verify(args.root, args.config, args.frozen, args.fit)
    csv_table(args.output / "verified-runs.csv", records)
    result = {"complete": len(records), "pending": pending,
              "optimizer_seconds": sum(r["optimizer_seconds"] for r in records),
              "last_segment_wall_seconds": sum(r["last_segment_wall_seconds"] for r in records)}
    atomic_json(args.output / "verification.json", result)
    print(json.dumps(result))
    if not pending:
        analyse(records, args.output)
        experiments(args.root, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "frozen", "fit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    main(parser.parse_args())
