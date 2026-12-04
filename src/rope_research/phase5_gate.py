"""Issue a hash-bound gate only after the real-data pilot and recovery checks."""

import argparse
import json
import sys
from pathlib import Path

import torch

from rope_research.data.download import sha256_file
from rope_research.phase5_data import FAMILIES, atomic_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate(root, corpus, config, output):
    protocol = read(config)
    fit = root / "frozen" / f"retrieval-{protocol['context']}.json"
    subset = root / "frozen"
    need(bool(read(fit)["common"]), "no benchmark common-fit examples")
    validation = read(subset / "validation.json")
    expected = sum(r["scored_bytes"] for r in validation["coverage"].values())
    reports = {key: read(root / "pilot" / key / "run.json")
               for key in ("standard", "character", "rescaled", "standard-control")}
    base = reports["standard"]
    for mode in ("standard", "character", "rescaled"):
        row = reports[mode]
        need(row["complete"] and row["bytes"] >= 1_000_000, f"incomplete real-data pilot: {mode}")
        need(row["validation"]["all"]["bytes"] == expected, f"validation byte drift: {mode}")
        for field in ("bytes", "tokens", "padding", "estimated_flops"):
            need(row[field] == base[field], f"matched exposure violation: {field}")
        for field in ("corpus_sha256", "order_sha256", "seed"):
            need(row["identity"][field] == base["identity"][field], f"pilot identity mismatch: {field}")
    for length in (256, 512):
        for micro in (1, 2, 4, 8):
            sweep = read(root / "sweep" / f"c{length}-m{micro}" / "run.json")
            need(sweep["complete"] and 0 < sweep["peak_allocated"] < 5.2 * 2**30, "unsafe or incomplete sweep")
    controller = reports["standard-control"]
    need(base["resumed_from"] > 0 and controller["complete"], "recovery path was not exercised")
    keys = ("bytes", "tokens", "nats", "grad_norm")
    need(
        len(base["history"]) == len(controller["history"])
        and all(a[key] == b[key] for a, b in zip(base["history"], controller["history"]) for key in keys),
        "resumed metrics differ from uninterrupted control",
    )
    left, right = (
        torch.load(root / "pilot" / mode / "checkpoint.pt", map_location="cpu", weights_only=True)["model"]
        for mode in ("standard", "standard-control")
    )
    need(all(torch.equal(left[k], right[k]) for k in left), "resumed model differs")
    need(set(validation["tokenizers_sha256"]) == set(FAMILIES), "tokenizer families changed")
    evaluation = read(root / "pilot" / "standard" / "eval" / "evaluation.json")
    target = read(subset / "test.json")
    need(evaluation["checkpoint_sha256"] == base["checkpoint_sha256"], "pilot evaluation checkpoint differs")
    need(evaluation["test"]["all"]["bytes"] == sum(r["scored_bytes"] for r in target["coverage"].values()),
         "test denominator changed")
    need(evaluation["retrieval"]["common_fit"]["count"] == len(read(fit)["common"]), "retrieval fit mismatch")
    gate = {
        "status": "pass", "protocol_sha256": sha256_file(config), "fit_sha256": sha256_file(fit),
        "corpus_sha256": sha256_file(corpus), "python": sys.version,
        "pilot_checkpoint_sha256": base["checkpoint_sha256"], "resume_bit_identical": True,
        **{f"{split}_sha256": sha256_file(subset / f"{split}.json") for split in ("train", "validation", "test")},
    }
    atomic_json(output, gate)
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "corpus", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    validate(args.root, args.corpus, args.config, args.output)
