import pytest

from rope_research.alignment.spans import (
    first_intersecting_token,
    intersecting_token_indices,
)


def test_multitoken_anchor_uses_first_intersection():
    offsets = [(0, 3), (3, 6), (6, 9)]
    assert intersecting_token_indices(offsets, 2, 7) == [0, 1, 2]
    assert first_intersecting_token(offsets, 2, 7) == 0


def test_alignment_failure_and_invalid_span():
    assert first_intersecting_token([(0, 2)], 3, 4) is None
    with pytest.raises(ValueError):
        first_intersecting_token([(0, 2)], 1, 1)

