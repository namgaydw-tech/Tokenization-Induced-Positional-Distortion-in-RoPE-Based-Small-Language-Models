"""Train BPE, WordPiece, and Unigram with shared preprocessing controls."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import tokenizers as tokenizers_package
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
REVERSIBLE_PREFIX = "⟨CONT⟩"


def _components() -> tuple[normalizers.Normalizer, pre_tokenizers.PreTokenizer, decoders.Decoder]:
    return normalizers.NFC(), pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()


def build_tokenizer(family: str) -> tuple[Tokenizer, trainers.Trainer]:
    normalization, pretokenizer, decoder = _components()
    if family == "bpe":
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        trainer = trainers.BpeTrainer(special_tokens=SPECIAL_TOKENS, show_progress=False)
    elif family in {"wordpiece", "wordpiece_reversible"}:
        prefix = "##" if family == "wordpiece" else REVERSIBLE_PREFIX
        tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]", continuing_subword_prefix=prefix))
        trainer = trainers.WordPieceTrainer(
            special_tokens=SPECIAL_TOKENS, show_progress=False, continuing_subword_prefix=prefix,
        )
    elif family == "unigram":
        tokenizer = Tokenizer(models.Unigram())
        trainer = trainers.UnigramTrainer(unk_token="[UNK]", special_tokens=SPECIAL_TOKENS, show_progress=False)
    else:
        raise ValueError(f"unsupported tokenizer family: {family}")
    tokenizer.normalizer = normalization
    tokenizer.pre_tokenizer = pretokenizer
    # Keep WordPiece's canonical ``##`` continuation convention.  The common
    # byte-level decoder is intentionally shared across families; any native
    # reconstruction mismatch is measured and excluded by the common-valid-
    # subset policy rather than hidden behind a family-specific rewrite.
    tokenizer.decoder = (
        decoders.Sequence([decoders.Replace(REVERSIBLE_PREFIX, ""), decoder])
        if family == "wordpiece_reversible" else decoder
    )
    return tokenizer, trainer


def train_tokenizer(family: str, texts: list[str], vocab_size: int, output_dir: Path) -> Tokenizer:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    fingerprint = hashlib.sha256()
    for text in texts:
        raw = text.encode("utf-8")
        fingerprint.update(len(raw).to_bytes(8, "big"))
        fingerprint.update(raw)
    training_sha256 = fingerprint.hexdigest()
    tokenizer_path = output_dir / "tokenizer.json"
    metadata_path = output_dir / "metadata.json"
    if tokenizer_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = {
            "family": family,
            "requested_vocab_size": vocab_size,
            "training_sha256": training_sha256,
            "tokenizers_version": tokenizers_package.__version__,
        }
        if all(metadata.get(key) == value for key, value in expected.items()):
            return Tokenizer.from_file(str(tokenizer_path))
    tokenizer, trainer = build_tokenizer(family)
    trainer.vocab_size = vocab_size
    tokenizer.train_from_iterator(texts, trainer=trainer, length=len(texts))
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(tokenizer_path))
    metadata = {
        "family": family,
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": SPECIAL_TOKENS,
        "normalization": "NFC",
        "pretokenization": "ByteLevel(add_prefix_space=False)",
        "training_documents": len(texts),
        "training_sha256": training_sha256,
        "tokenizers_version": tokenizers_package.__version__,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return tokenizer

