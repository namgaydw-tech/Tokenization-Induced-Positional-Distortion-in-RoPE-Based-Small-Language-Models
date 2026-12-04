"""Tokenization-induced positional and rotary phase discrepancy metrics."""

from __future__ import annotations

import numpy as np


def rope_frequencies(rotary_dimension: int, theta_base: float = 10_000.0) -> np.ndarray:
    if rotary_dimension <= 0 or rotary_dimension % 2:
        raise ValueError("rotary_dimension must be a positive even integer")
    indices = np.arange(0, rotary_dimension, 2, dtype=np.float64)
    return theta_base ** (-indices / rotary_dimension)


def normalized_character_distance(character_distance: float, scale: float) -> float:
    if scale <= 0:
        raise ValueError("scale must be positive")
    return character_distance / scale


def signed_discrepancy(token_distance: float, character_distance: float, scale: float) -> float:
    return token_distance - normalized_character_distance(character_distance, scale)


def relative_discrepancy(token_distance: float, character_distance: float, scale: float) -> float:
    reference = normalized_character_distance(character_distance, scale)
    return abs(token_distance - reference) / max(abs(reference), 1e-12)


def phase_discrepancy(
    token_distance: float,
    character_distance: float,
    scale: float,
    rotary_dimension: int,
    theta_base: float = 10_000.0,
) -> np.ndarray:
    delta = signed_discrepancy(token_distance, character_distance, scale)
    return 1.0 - np.cos(delta * rope_frequencies(rotary_dimension, theta_base))


def mean_phase_discrepancy(*args, **kwargs) -> float:
    return float(np.mean(phase_discrepancy(*args, **kwargs)))

