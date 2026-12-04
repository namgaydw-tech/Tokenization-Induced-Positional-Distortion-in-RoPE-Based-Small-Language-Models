"""Tokenizer metrics normalized to raw characters and bytes."""

from __future__ import annotations

from collections import Counter

from tokenizers import Tokenizer


def measure_tokenizer(tokenizer: Tokenizer, texts: list[str]) -> dict:
    token_count = character_count = byte_count = unknown_count = reconstruction_failures = 0
    vocabulary_use: Counter[int] = Counter()
    unk_id = tokenizer.token_to_id("[UNK]")
    for text in texts:
        encoding = tokenizer.encode(text, add_special_tokens=False)
        token_count += len(encoding.ids)
        character_count += len(text)
        byte_count += len(text.encode("utf-8"))
        unknown_count += sum(token_id == unk_id for token_id in encoding.ids)
        vocabulary_use.update(encoding.ids)
        if tokenizer.decode(encoding.ids, skip_special_tokens=False) != text:
            reconstruction_failures += 1
    return {
        "documents": len(texts),
        "tokens": token_count,
        "characters": character_count,
        "utf8_bytes": byte_count,
        "tokens_per_character": token_count / character_count,
        "bytes_per_token": byte_count / token_count,
        "unknown_rate": unknown_count / token_count,
        "reconstruction_failures": reconstruction_failures,
        "used_vocabulary_items": len(vocabulary_use),
        "vocabulary_utilization": len(vocabulary_use) / tokenizer.get_vocab_size(),
    }


def char_to_byte_offsets(text: str, offsets: list[tuple[int, int]]) -> list[tuple[int, int]]:
    prefix = [0]
    for character in text:
        prefix.append(prefix[-1] + len(character.encode("utf-8")))
    if any(start < 0 or end < start or end > len(text) for start, end in offsets):
        raise ValueError("invalid character offset")
    return [(prefix[start], prefix[end]) for start, end in offsets]

