import numpy as np
import pytest

from rope_research.mathematics.distortion import (
    mean_phase_discrepancy,
    phase_discrepancy,
    rope_frequencies,
    signed_discrepancy,
)


def test_rope_frequency_definition():
    frequencies = rope_frequencies(8)
    np.testing.assert_allclose(frequencies, [1.0, 0.1, 0.01, 0.001])


def test_phase_discrepancy_range_and_identity():
    discrepancy = phase_discrepancy(4, 12, 3, 64)
    assert np.all(discrepancy == 0)
    nonzero = phase_discrepancy(5, 12, 3, 64)
    assert np.all((0 <= nonzero) & (nonzero <= 2))
    assert mean_phase_discrepancy(5, 12, 3, 64) > 0


def test_invalid_scale_rejected():
    with pytest.raises(ValueError):
        signed_discrepancy(1, 1, 0)

