"""Plot measurements from completed pilot reports."""

import argparse
import json
from pathlib import Path

from rope_research.audit import draw


def render(source, output):
    output.mkdir(parents=True, exist_ok=True)
    reports = {p.parent.name: json.loads(p.read_text()) for p in source.glob("*/pilot.json")}
    if not reports:
        raise ValueError("no pilot reports under source")
    draw(output, "training-loss", {
        mode: [(row["step"], row["loss"], row["tokens"]) for row in report["history"]]
        for mode, report in reports.items()
    }, "Training NLL (nats/token)", line=True)
    draw(output, "training-throughput", {"pilot": [
        (mode, report["tokens_per_second"], sum(row["tokens"] for row in report["history"]))
        for mode, report in reports.items()
    ]}, "Training tokens per second")
    if all(r["peak_allocated"] is not None for r in reports.values()):
        draw(output, "training-vram", {
            kind: [(mode, report[kind] / 2**20, len(report["history"]))
                   for mode, report in reports.items()]
            for kind in ("peak_allocated", "peak_reserved")
        }, "Peak GPU memory (MiB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.source, args.output)
