"""Command-line entry points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data.integrity import integrity_report
from .data.synthetic import generate_documents, iter_training_text, write_corpus
from .evaluation.intrinsic import estimate_characters_per_token, measure_positional_distortion
from .tokenization.metrics import measure_tokenizer
from .tokenization.train import train_tokenizer


def run_smoke(output: Path, target_bytes: int, vocab_size: int, seed: int) -> dict:
    documents = generate_documents(target_bytes=target_bytes, seed=seed)
    corpus_stats = write_corpus(documents, output / "dataset")
    integrity = integrity_report(documents)
    training_texts = list(iter_training_text(documents))
    evaluation_texts = [document.text for document in documents if document.split != "train"]
    evaluation_documents = [document for document in documents if document.split != "train"]
    tokenizer_metrics = {}
    positional_metrics = {}
    for family in ("bpe", "wordpiece", "unigram"):
        tokenizer = train_tokenizer(family, training_texts, vocab_size, output / "tokenizers" / family)
        tokenizer_metrics[family] = measure_tokenizer(tokenizer, evaluation_texts)
        scale = estimate_characters_per_token(tokenizer, training_texts)
        positional_metrics[family] = measure_positional_distortion(
            tokenizer, evaluation_documents, scale
        )
    report = {
        "config": {"target_bytes": target_bytes, "vocab_size": vocab_size, "seed": seed},
        "corpus": corpus_stats,
        "integrity": integrity,
        "tokenizers": tokenizer_metrics,
        "positional_distortion": positional_metrics,
    }
    (output / "measurements.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def smoke_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-bytes", type=int, default=1_048_576)
    parser.add_argument("--vocab-size", type=int, default=1_024)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.output, args.target_bytes, args.vocab_size, args.seed), indent=2))


if __name__ == "__main__":
    smoke_main()

