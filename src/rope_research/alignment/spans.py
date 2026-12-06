"""Half-open span alignment policies."""

from __future__ import annotations


def intersecting_token_indices(
    token_offsets: list[tuple[int, int]], anchor_start: int, anchor_end: int
) -> list[int]:
    if anchor_start < 0 or anchor_end <= anchor_start:
        raise ValueError("anchor must be a non-empty half-open span")
    return [
        index
        for index, (token_start, token_end) in enumerate(token_offsets)
        if token_start < token_end and token_start < anchor_end and anchor_start < token_end
    ]


def first_intersecting_token(
    token_offsets: list[tuple[int, int]], anchor_start: int, anchor_end: int
) -> int | None:
    matches = intersecting_token_indices(token_offsets, anchor_start, anchor_end)
    return matches[0] if matches else None


def quartile_anchor_pair(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return one-code-point spans at the interior quartiles of nonempty text."""
    left, right = len(text) // 4, 3 * len(text) // 4
    return (left, left + 1), (right, right + 1)

