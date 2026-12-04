import torch

from rope_research.positional_encoding.rotary import (
    apply_rope,
    character_positions,
    token_positions,
)


def test_character_positions_reduce_to_token_positions():
    token = token_positions(2, 6)
    starts = token * 4
    torch.testing.assert_close(character_positions(starts, 4), token)


def test_rope_preserves_pair_norms_and_supports_fractional_positions():
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(2, 3, 5, 8, generator=generator)
    positions = token_positions(2, 5) + 0.25
    rotated = apply_rope(x, positions)
    original_norm = x[..., 0::2].square() + x[..., 1::2].square()
    rotated_norm = rotated[..., 0::2].square() + rotated[..., 1::2].square()
    torch.testing.assert_close(rotated_norm, original_norm, rtol=1e-5, atol=1e-6)


def test_relative_position_identity_for_dot_products():
    q = torch.tensor([[[[0.2, 0.7, -0.3, 0.5]]]])
    k = torch.tensor([[[[0.8, -0.1, 0.4, 0.9]]]])
    q_at_m = apply_rope(q, torch.tensor([[3.5]]))
    k_at_n = apply_rope(k, torch.tensor([[8.0]]))
    q_at_zero = apply_rope(q, torch.tensor([[0.0]]))
    k_at_delta = apply_rope(k, torch.tensor([[4.5]]))
    torch.testing.assert_close((q_at_m * k_at_n).sum(), (q_at_zero * k_at_delta).sum())

