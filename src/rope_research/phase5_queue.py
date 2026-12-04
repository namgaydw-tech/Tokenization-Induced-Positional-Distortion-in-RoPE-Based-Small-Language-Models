"""Sequential exposure and opt-in compute-matched training queues."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from rope_research.data.download import sha256_file
from rope_research.phase5_data import atomic_json, token_path


def main(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    gate = json.loads(args.gate.read_text(encoding="utf-8"))
    hashes = {"protocol_sha256": sha256_file(args.config), "fit_sha256": sha256_file(args.fit),
              "corpus_sha256": sha256_file(args.corpus)}
    if any(gate.get(k) != v for k, v in hashes.items()) or gate.get("status") != "pass":
        raise ValueError("verified feasibility and scoring gate missing or stale")
    for split in ("train", "validation", "test"):
        if gate.get(f"{split}_sha256") != sha256_file(args.frozen / f"{split}.json"):
            raise ValueError(f"frozen {split} subset differs from the gate")
    if args.flops is not None and args.flops <= 0:
        raise ValueError("FLOP budget must be positive")
    jobs = []
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("each registered seed may appear only once")
    for seed in args.seeds:
        if seed not in config["seeds"]:
            raise ValueError(f"unregistered seed {seed}")
        for i, run_id in enumerate(config["run_order"]):
            family, mode = config["families"][i % 3], config["modes"][i // 3]
            jobs.append((seed, run_id, family, mode))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "queue.json"
    identity = {**hashes, "seeds": args.seeds, "flops": args.flops,
                "benchmark_sha256": sha256_file(args.benchmark) if args.benchmark else None}
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))["identity"] != identity:
        raise ValueError("queue identity changed; use a new output directory")
    for index, (seed, run_id, family, mode) in enumerate(jobs):
        dest = args.output / f"{run_id}-s{seed}"
        summary = dest / "run.json"
        atomic_json(manifest, {"identity": identity, "state": "running", "job_index": index, "job": dest.name})
        command = [
            sys.executable, "-m", "rope_research.phase5", "--corpus", str(args.corpus),
            "--frozen", str(args.frozen), "--tokenizer", str(token_path(args.tokenizers, family)),
            "--family", family, "--mode", mode, "--seed", str(seed), "--output", str(dest),
            "--context", str(config["context"]), "--micro", str(config["micro"]),
            "--effective", str(config["effective_windows"]), "--bytes",
            str(config["exposure_bytes"] if args.flops is None else args.candidate_bytes),
        ]
        if args.flops is not None:
            command.extend(("--flops", str(args.flops)))
        try:
            if not summary.exists() or not json.loads(summary.read_text(encoding="utf-8"))["complete"]:
                subprocess.run(command, check=True)
            evaluation = dest / "eval" / "evaluation.json"
            checkpoint = dest / "checkpoint.pt"
            if args.benchmark and (
                not evaluation.exists() or json.loads(evaluation.read_text(encoding="utf-8"))["checkpoint_sha256"]
                != sha256_file(checkpoint)
            ):
                subprocess.run([
                    sys.executable, "-m", "rope_research.phase5_eval", "--corpus", str(args.corpus),
                    "--frozen", str(args.frozen), "--tokenizer", str(token_path(args.tokenizers, family)),
                    "--checkpoint", str(checkpoint), "--benchmark", str(args.benchmark),
                    "--fit", str(args.fit), "--output", str(evaluation.parent),
                ], check=True)
        except subprocess.CalledProcessError as exc:
            atomic_json(manifest, {"identity": identity, "state": "failed", "job": dest.name,
                                   "exit_code": exc.returncode})
            raise
    atomic_json(manifest, {"identity": identity, "state": "complete", "runs": len(jobs)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("config", "gate", "corpus", "frozen", "fit", "tokenizers", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--flops", type=int)
    parser.add_argument("--candidate-bytes", type=int, default=20_000_000)
    parser.add_argument("--benchmark", type=Path)
    main(parser.parse_args())
