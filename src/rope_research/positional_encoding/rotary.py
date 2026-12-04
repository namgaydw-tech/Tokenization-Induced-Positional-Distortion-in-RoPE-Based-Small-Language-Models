"""Fractional-position Rotary Position Embedding primitives."""

from __future__ import annotations

import torch
from torch import Tensor


def inverse_frequencies(dimension: int, theta_base: float = 10_000.0, device=None) -> Tensor:
    if dimension <= 0 or dimension % 2:
        raise ValueError("dimension must be positive and even")
    indices = torch.arange(0, dimension, 2, dtype=torch.float32, device=device)
    return theta_base ** (-indices / dimension)


def token_positions(batch_size: int, sequence_length: int, *, device=None) -> Tensor:
    return torch.arange(sequence_length, dtype=torch.float32, device=device).expand(batch_size, -1)


def character_positions(character_starts: Tensor, scale: float) -> Tensor:
    if scale <= 0:
        raise ValueError("scale must be positive")
    return character_starts.to(torch.float32) / scale


def rescaled_positions(positions: Tensor, scale: float) -> Tensor:
    if scale <= 0:
        raise ValueError("scale must be positive")
    return positions.to(torch.float32) / scale


def apply_rope(x: Tensor, positions: Tensor, theta_base: float = 10_000.0) -> Tensor:
    """Apply RoPE to [batch, heads, sequence, dimension] at fractional positions."""
    if x.ndim != 4 or x.shape[-1] % 2:
        raise ValueError("x must have shape [batch, heads, sequence, even_dimension]")
    if positions.shape != (x.shape[0], x.shape[2]):
        raise ValueError("positions must have shape [batch, sequence]")
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    frequencies = inverse_frequencies(x.shape[-1], theta_base, x.device)
    angles = positions[:, None, :, None].to(dtype) * frequencies[None, None, None, :]
    even, odd = x[..., 0::2].to(dtype), x[..., 1::2].to(dtype)
    cosine, sine = torch.cos(angles), torch.sin(angles)
    output = torch.empty_like(x)
    output[..., 0::2] = even * cosine - odd * sine
    output[..., 1::2] = even * sine + odd * cosine
    return output

