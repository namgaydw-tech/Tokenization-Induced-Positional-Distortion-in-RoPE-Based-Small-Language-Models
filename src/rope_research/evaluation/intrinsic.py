"""Intrinsic anchor-distance and rotary-phase measurements."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from tokenizers import Tokenizer

from rope_research.alignment.spans import first_intersecting_token
from rope_research.data.synthetic import Document
from rope_research.mathematics.distortion import mean_phase_discrepancy


def estimate_characters_per_token(tokenizer: Tokenizer, training_texts: list[str]) -> float:
    characters = sum(len(text) for text in training_texts)
    tokens = sum(len(tokenizer.encode(text, add_special_tokens=False).ids) for text in training_texts)
    if tokens == 0:
        raise ValueError("cannot estimate scale from zero tokens")
    return characters / tokens


def _anchor_pair(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    # Interior quartiles avoid special leading/trailing whitespace behavior.
    left = max(0, len(text) // 4)
    right = min(len(text) - 1, (3 * len(text)) // 4)
    return (left, left + 1), (right, right + 1)


def measure_positional_distortion(
    tokenizer: Tokenizer,
    documents: list[Document],
    scale: float,
    rotary_dimension: int = 64,
) -> dict:
    by_domain: dict[str, list[tuple[float, float]]] = defaultdict(list)
    failures = ambiguities = 0
    for document in documents:
        encoding = tokenizer.encode(document.text, add_special_tokens=False)
        first_span, second_span = _anchor_pair(document.text)
        first = first_intersecting_token(encoding.offsets, *first_span)
        second = first_intersecting_token(encoding.offsets, *second_span)
        if first is None or second is None:
            failures += 1
            continue
        if len({i for i, offset in enumerate(encoding.offsets) if offset == first_span}) > 1:
            ambiguities += 1
        char_distance = second_span[0] - first_span[0]
        token_distance = second - first
        discrepancy = abs(token_distance - char_distance / scale)
        phase = mean_phase_discrepancy(
            token_distance, char_distance, scale, rotary_dimension
        )
        by_domain[document.domain].append((discrepancy, phase))
    combined = [value for values in by_domain.values() for value in values]
    if not combined:
        raise ValueError("all anchor alignments failed")

    def summarize(values: list[tuple[float, float]]) -> dict:
        return {
            "aligned_pairs": len(values),
            "mean_absolute_positional_discrepancy": float(np.mean([v[0] for v in values])),
            "median_absolute_positional_discrepancy": float(np.median([v[0] for v in values])),
            "mean_phase_discrepancy": float(np.mean([v[1] for v in values])),
        }

    return {
        "training_characters_per_token_scale": scale,
        "rotary_dimension": rotary_dimension,
        "alignment_failures": failures,
        "alignment_ambiguities": ambiguities,
        "overall": summarize(combined),
        "by_domain": {domain: summarize(values) for domain, values in sorted(by_domain.items())},
    }

