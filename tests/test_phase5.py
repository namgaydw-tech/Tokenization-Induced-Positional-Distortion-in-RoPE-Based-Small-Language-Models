import math

import pytest
import torch

from rope_research.model import Decoder, ModelConfig
from rope_research.phase5 import bpb, cost, evaluate, losses
from rope_research.phase5_analysis import holm, paired_bootstrap, seed_effect
from rope_research.phase5_data import Window, exact, selected, windows
from rope_research.phase5_eval import greedy_batch, prepare
from rope_research.tokenization.prefix import PrefixCodec
from rope_research.tokenization.train import train_tokenizer


def test_sliding_windows_count_every_target_and_byte_once():
    ids = list(range(17))
    sizes = [0, *([2, 1, 1, 3, 4] * 3), 0]
    chunks = list(windows(ids, list(range(17)), sizes, "math", context=5, overlap=3))
    assert [t for w in chunks for t in w.targets if t != -100] == ids[1:]
    assert sum(w.scored_bytes for w in chunks) == sum(sizes)
    assert sum(w.eos for w in chunks) == 1
    assert all(len(w.targets) == len(w.ids) <= 5 for w in chunks)
    assert chunks[1].starts[0] == 3
    assert bpb(math.log(2) * sum(sizes), sum(sizes)) == pytest.approx(1)


def test_bpb_aggregation_and_eos_exclusion_for_uniform_logits():
    config = ModelConfig(vocab=8, width=8, heads=2, hidden=16, layers=1, context=4)
    model = Decoder(config)
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    groups = [
        Window([1, 2, 3], [0, 0, 2], [2, 3, 4], "math", 3, 0, True),
        Window([1, 5], [0, 0], [5, 4], "natural", 1, 0, True),
    ]
    result = evaluate(model, groups, 0, torch.device("cpu"), False, 2)["all"]
    assert result["bytes"] == 4 and result["target_tokens"] == 3 and result["eos_targets"] == 2
    assert result["bpb"] == pytest.approx(2.25)
    assert result["eos_nats"] == pytest.approx(2 * math.log(8))


def test_token_weighted_accumulation_matches_padded_combined_batch():
    torch.manual_seed(42)
    config = ModelConfig(vocab=8, width=8, heads=2, hidden=16, layers=1, context=4)
    model = Decoder(config)
    data = [
        Window([1, 2, 3], [0, 0, 2], [2, 3, 4], "math", 3, 0, True),
        Window([1], [0], [4], "natural", 0, 0, True),
    ]
    device = torch.device("cpu")
    (losses(model, data, 0, device, False).sum() / 4).backward()
    expected = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    for sample in data:
        (losses(model, [sample], 0, device, False).sum() / 4).backward()
    for p, target in zip(model.parameters(), expected):
        torch.testing.assert_close(p.grad, target, atol=2e-6, rtol=1e-4)
    assert cost(data, 1, 100, config) == (4, 6 * 100 * 4 + 12 * 8 * 10)
    assert cost(data, 2, 100, config)[0] == 6


def test_prefix_coordinates_for_split_utf8_and_invalid_streams():
    codec = object.__new__(PrefixCodec)
    codec.pieces = {0: b"", 1: b"\xe2", 2: b"\x88", 3: b"\x91", 4: b"A",
                    5: b"\xcc", 6: b"\x81", 7: b"\xff", 8: b""}
    codec.unknown = 9
    ids = [0, 1, 2, 3, 4, 5, 6, 8]
    assert codec.positions(ids) == [0, 0, 0, 0, 1, 2, 2, 3]
    assert exact(codec, ids, "∑Á")
    assert not exact(codec, ids, "∑Á")
    assert codec.positions([0, 1, 4, 7, 8]) == [0, 0, 0, 2, 3]
    assert codec.positions([1, 2, 8]) == [0, 0, 0]
    assert codec.decode([1, 2, 8]) == "�"
    assert not exact(codec, [1, 2, 8], "�")


def test_exposure_order_repeats_only_after_full_epoch():
    rows = [{"sha256": str(i), "utf8_bytes": 4} for i in range(3)]
    actual = list(selected(rows, 42, 13))
    assert len({r["sha256"] for r in actual[:3]}) == 3
    assert len(actual) == 4
    assert actual == list(selected(rows, 42, 13))


def test_fragmentation_decomposes_into_density_and_local_residual():
    delta_t, delta_c, scale, density = 27, 93, 3.6, 0.3
    local = delta_t / delta_c
    assert delta_t - delta_c / scale == pytest.approx(delta_c * (local - 1 / scale))
    assert delta_t - delta_c / scale == pytest.approx(
        delta_c * (local - density) + delta_c * (density - 1 / scale)
    )


def test_retrieval_preserves_prompt_and_scores_only_candidate(tmp_path):
    text = "Needle a: 123\nWhere is a?"
    tok = train_tokenizer("bpe", [f"{text}\nAnswer: {i}\n" for i in (123, 456)] * 20, 128, tmp_path)
    codec = PrefixCodec(tok)
    prefix, groups = prepare({"text": text, "domain": "synthetic"}, ["123", "456"], tok, codec, 64)
    for w, answer in zip(groups, ("123", "456")):
        assert w.ids[:len(prefix)] == prefix
        assert codec.decode([t for t in w.targets if t != -100]) == f" {answer}\n"
    model = Decoder(ModelConfig(
        vocab=tok.get_vocab_size(), width=8, heads=2, hidden=16, layers=1, context=64,
    ))
    assert len(greedy_batch(model, [prefix], codec, torch.device("cpu"), None)) == 1
    assert prepare({"text": text, "domain": "synthetic"}, ["123", "456"], tok, codec, 5) is None


def test_seed_uncertainty_and_matched_pair_bootstrap_are_separate():
    rows = [{"sample_id": f"{pair}-{index}", "pair_id": str(pair), "template_family": "A",
             "common_fit": True, "exact_match": False} for pair in range(6) for index in range(2)]
    improvement = [dict(row, exact_match=True) for row in rows[:-1]]
    result = paired_bootstrap(rows, improvement, "exact_match", repetitions=30)
    assert result == {"pairs": 5, "templates": 1, "delta": 1.0, "ci95": [1.0, 1.0]}
    assert seed_effect([1])["p"] is None
    assert seed_effect([1, 1, 1])["p"] == 0.25
    assert holm({"x": 0.02, "y": 0.03, "z": 0.04}) == {"x": 0.06, "y": 0.06, "z": 0.06}
