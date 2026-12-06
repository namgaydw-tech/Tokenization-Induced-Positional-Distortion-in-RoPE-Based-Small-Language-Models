"""Verify inherited publication evidence without training or changing the inputs."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from rope_research.data.download import sha256_file
from rope_research.phase6_audit import csv_table, read, require, verify
from rope_research.phase7_analysis import replicate

M = Path("manifests")
P7 = M / "phase7"
SC = M / "scalability"
ASSETS = ("svg", "pdf", "png")


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def check(path, expected):
    require(sha256_file(path) == expected, f"SHA-256 mismatch: {path}")
    return expected


def audit_runs(root, out):
    experiments = root / "experiments"
    p7 = experiments / "phase7"
    p5 = experiments / "phase5"
    frozen = p5 / "frozen"
    configs = Path("configs/experiments")
    original = configs / "phase5.json"
    replication = configs / "phase7_replication.json"
    registration = read(P7 / "replication-registration.json")
    registration_files = {
        "plan": configs / "phase7-replication-plan.md",
        "configuration": replication, "original_configuration": original,
        "original_gate": p5 / "gate.json",
        "exposure_ledger": P7 / "exposure-verified-runs.csv",
        "compute_ledger": P7 / "compute-verified-runs.csv",
        "compute_shapes": P7 / "compute-shapes.csv",
        "paired_regimes": P7 / "regime-paired-seeds.csv",
        "corpus": root / "datasets/external-010-final/corpus.parquet",
        "benchmark": root / "datasets/posdist-006-v2/raw.parquet",
        "fit": frozen / "retrieval-256.json",
        "analysis": Path("src/rope_research/phase7_analysis.py"),
        "training": Path("src/rope_research/phase5.py"),
        "queue": Path("src/rope_research/phase5_queue.py"),
        **{split: frozen / f"{split}.json" for split in ("train", "validation", "test")},
    }
    checked = {}
    for key, path in registration_files.items():
        checked[key] = check(path, registration["sha256"][key])
    checked["registration"] = check(p7 / "replication-registration.json",
                                    sha256_file(P7 / "replication-registration.json"))
    tok_root = experiments / "phase234-external-8192/tokenizers"
    for family, digest in read(frozen / "train.json")["tokenizers_sha256"].items():
        checked[f"frozen_{family}"] = check(tok_root / family / "tokenizer.json", digest)
    ledger, matrices = [], {}
    cap = read(P7 / "compute-verification.json")["cap"]
    for regime, directory, config, flops, count in (
        ("exposure", p5 / "primary", original, None, 27),
        ("compute", p7 / "compute", original, cap, 27),
        ("independent", p7 / "replication", replication, None, 45),
    ):
        live, pending = verify(directory, config, frozen, registration_files["fit"], flops=flops)
        manifest = rows(P7 / f"{regime}-verified-runs.csv")
        live_hashes = {r["run"]: (r["sha256"], r["evaluation_sha256"]) for r in live}
        expected = {r["run"]: (r["sha256"], r["evaluation_sha256"]) for r in manifest}
        require(not pending and len(live) == len(expected) == count and live_hashes == expected,
                f"incomplete or altered {regime} matrix")
        require(all(r["exact_match"] == 0 for r in live), f"greedy result changed in {regime}")
        matrices[regime] = live
        for row in live:
            evidence = directory / row["run"]
            run = read(evidence / "run.json")
            ledger.append({
                "category": "confirmatory" if regime == "independent" else "exploratory",
                "phase": "V" if regime == "exposure" else "VII",
                "regime": regime, "run": row["run"], "dataset": "external-010-final",
                "family": row["family"], "vocabulary": 8192, "mode": row["mode"], "seed": row["seed"],
                "model": run["identity"]["model"], "metrics": row,
                "artifacts": {"checkpoint": row["sha256"], "evaluation": row["evaluation_sha256"],
                           "retrieval": read(evidence / "eval/evaluation.json")["retrieval_sha256"],
                           "run_record": sha256_file(evidence / "run.json")},
                "manuscript": "Predictive performance",
                "support": ["regimes", "domain-effects"] if regime != "independent" else
                ["replication-primary-intervals", "replication-seed-effects.csv"],
                "inference": "five seed aggregates" if regime == "independent" else
                "three paired seeds, exploratory",
            })
    with TemporaryDirectory() as scratch:
        path = Path(scratch)
        replicate(matrices["exposure"], matrices["independent"], path)
        require(read(path / "replication-primary.json") == read(P7 / "replication-primary.json"),
                "the primary inference recomputed from evaluations differs")
        require(rows(path / "replication-seed-effects.csv") == rows(P7 / "replication-seed-effects.csv"),
                "the paired seed effects recomputed from evaluations differ")
    pilots = {"logs": rows(P7 / "log-sensitivity.csv"),
              "context": rows(P7 / "context-ablation.csv"),
              "retrieval": read(P7 / "retrieval-positive-control.json")["runs"]}
    for row in rows(P7 / "pilot-verified-runs.csv"):
        stage, name = row["stage"], row["run"]
        directory = p7 / stage / name
        record = "result.json" if stage == "retrieval" else "run.json"
        check(directory / "checkpoint.pt", row["checkpoint_sha256"])
        check(directory / record, row["run_record_sha256"])
        source = read(directory / record)
        if stage == "retrieval":
            expected = next(r for r in pilots[stage]
                            if f'{r["architecture"]["mode"]}-{r["objective"]}' == name)
            model = source["architecture"]
            require(len(source["validation"]) == 6, f"incomplete validation: {name}")
        else:
            expected = next(r for r in pilots[stage] if
                            (r["run"] if stage == "logs" else f'c{r["context"]}-{r["mode"]}') == name)
            model = source["identity"]["model"]
            require(source["complete"], f"incomplete pilot: {name}")
        require(expected["checkpoint_sha256"] == row["checkpoint_sha256"]
                and model["mode"] == row["mode"], f"pilot identity: {name}")
        ledger.append({
            "category": "bounded pilot", "phase": "VII", "regime": stage, "run": name,
            "dataset": {"logs": "HDFS sessions plus Linux and OpenSSH evaluation",
                     "context": "external-010-final", "retrieval": "short practice"}[stage],
            "family": "bpe", "mode": row["mode"], "seed": int(row["seed"]), "model": model,
            "metrics": expected, "artifacts": {"checkpoint": row["checkpoint_sha256"],
                                         "run_record": row["run_record_sha256"]},
            "manuscript": "Negative results and supplementary bounded follow-ups",
            "support": {"logs": "log-system-sensitivity", "context": "context-length-ablation",
                     "retrieval": "retrieval-learning"}[stage],
            "inference": "engineering diagnostic, no population inference",
        })
    require(Counter(r["regime"] for r in ledger) ==
            {"exposure": 27, "compute": 27, "independent": 45, "logs": 3, "context": 9, "retrieval": 6},
            "unexpected model counts")
    csv_table(out / "model-ledger.csv", [
        {k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
         for k, v in row.items()} for row in ledger
    ])
    return checked


def audit_fits(root, out):
    experiments = root / "experiments"
    summary = {}
    ledger = []
    for label, filename, corpus in (
        ("foundation", "vocabulary-sweep", "external-010-final"),
        ("scalability", "tokenizer-measurements", "external-100-v1"),
    ):
        study = read(M / label / f"{filename}.json")
        folder = experiments / f"{label}-validation" / "vocabulary"
        check(root / "datasets" / corpus / "corpus.parquet", study["corpus_sha256"])
        data_hashes = study["output_sha256"] if label == "foundation" else study["sha256"]
        for name, digest in data_hashes.items():
            check(folder / name, digest)
        keys = set()
        for fit in study["fits"]:
            family, size = fit["family"], fit.get("size", fit.get("requested_vocab"))
            path = folder / "tokenizers" / str(size) / family
            check(path / "tokenizer.json", fit["tokenizer_sha256"])
            if "validation_sha256" in fit:
                check(path / "validation.parquet", fit["validation_sha256"])
            keys.add((family, size))
            ledger.append({"category": "intrinsic tokenizer", "phase": label, "dataset": corpus,
                           "family": family, "vocab": size, "kind": "vocabulary sweep",
                           "positional_encoding": "intrinsic only", "training_seed": "",
                           "architecture": "tokenizer only",
                           "measurements": json.dumps(fit, sort_keys=True),
                           "manuscript": "Tokenizer sensitivity", "support": "vocabulary-rank"})
        require(len(keys) == len(study["fits"]) == 20, label)
        summary[label] = {"fits": len(keys), "corpus_sha256": study["corpus_sha256"],
                          "registered_measurement_files": len(data_hashes)}
        for fit in study.get("fresh_refits", []):
            family = fit["family"]
            check(folder / "fresh-refits/1024" / family / "tokenizer.json", fit["second_sha256"])
            ledger.append({"category": "intrinsic reproducibility", "phase": label, "dataset": corpus,
                           "family": family, "vocab": 1024, "kind": "fresh refit",
                           "positional_encoding": "intrinsic only", "training_seed": "",
                           "architecture": "tokenizer only",
                           "measurements": json.dumps(fit, sort_keys=True),
                           "manuscript": "Supplementary reproducibility", "support": "fresh-fit-repeatability"})
    csv_table(out / "tokenizer-ledger.csv", ledger)
    return summary


def audit_figures(root, out):
    experiments = root / "experiments"
    release = experiments / "phase7/release"
    foundation = experiments / "foundation-validation/vocabulary"
    scaling = experiments / "scalability-validation"
    inherited = []
    for row in rows(release / "figures.csv"):
        paths = {k: experiments / row[k] for k in (*ASSETS, "data")}
        for kind, path in paths.items():
            check(path, row[f"{kind}_sha256"])
        inherited.append((row["svg"].removesuffix(".svg"), paths))
    registered = read(M / "foundation/vocabulary-sweep.json")["output_sha256"]
    for svg in sorted(foundation.glob("*.svg")):
        paths = {k: svg.with_suffix(f".{k}") for k in ASSETS}
        paths["data"] = svg.with_suffix(".csv")
        require(all(p.name in registered for p in paths.values()), svg.name)
        inherited.append((f"foundation/{svg.stem}", paths))
    scaling_reg = read(SC / "release-verification.json")
    with ZipFile(scaling / "scalability-figures.zip") as archive:
        check(scaling / "scalability-figures.zip", scaling_reg["bundle_sha256"])
        require(archive.testzip() is None, "scalability zip CRC")
        for name, digest in scaling_reg["files"].items():
            require(hashlib.sha256(archive.read(name)).hexdigest() == digest, name)
    for name, item in read(SC / "figure-manifest.json")["figures"].items():
        paths = {k: SC / "figures" / f"{name}.{k}" for k in ASSETS}
        for kind, path in paths.items():
            check(path, item["sha256"][kind])
        paths.update({f"data_{i}": SC / filename for i, filename in enumerate(item["source_tables"], 1)})
        inherited.append((f"scalability/{name}", paths))
    require(len(inherited) == 87, "expected 87 inherited sets")
    inventory = []
    known = {}
    with ZipFile(out / "complete-figure-archive.zip", "w", ZIP_DEFLATED) as archive:
        for name, paths in inherited:
            pdf = paths["pdf"].read_bytes()
            require(pdf.startswith(b"%PDF") and b"/Subtype /Image" not in pdf, name)
            require("<svg" in paths["svg"].read_text(encoding="utf-8"), name)
            with Image.open(paths["png"]) as picture:
                require(len(picture.info.get("dpi", ())) == 2
                        and all(abs(dpi - 300) < 0.05 for dpi in picture.info["dpi"]), name)
                digest = hashlib.sha256(picture.tobytes()).hexdigest()
                pixels = (picture.size, picture.mode, digest)
            fingerprint = (pixels, tuple(sha256_file(p) for k, p in paths.items() if k.startswith("data")))
            canonical = known.setdefault(fingerprint, name)
            record = {"figure": name, "canonical": canonical, "assets": {}}
            for kind, path in paths.items():
                member = f"{name}/{path.name}"
                record["assets"][kind] = {"file": member, "sha256": sha256_file(path)}
                if canonical == name:
                    archive.write(path, member)
            inventory.append(record)
        archive.writestr("inventory.json", json.dumps(inventory, indent=2) + "\n")
    with ZipFile(out / "complete-figure-archive.zip") as archive:
        require(archive.testzip() is None, "publication figure archive CRC")
    (out / "inherited-figure-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    return {"reported_sets": len(inherited), "unique_measured_sets": len(known)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for folder in ("Verification", "Reproducibility", "Figures"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", "e54b224", "HEAD"], check=True)
    integrity = {
        "registered_inputs": audit_runs(args.artifact_root, args.output / "Reproducibility"),
        "vocabulary": audit_fits(args.artifact_root, args.output / "Reproducibility"),
        "figures": audit_figures(args.artifact_root, args.output / "Figures"),
        "core_runs": {"exposure": 27, "compute": 27, "replication": 45},
        "bounded_pilots": {"retrieval": 6, "context": 9, "logs": 3},
    }
    result = json.dumps(integrity, indent=2) + "\n"
    (args.output / "Verification/evidence-verification.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
