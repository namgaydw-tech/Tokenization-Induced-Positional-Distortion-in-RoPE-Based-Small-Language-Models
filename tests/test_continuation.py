import pytest
import torch

from rope_research.benchmark import records
from rope_research.data.external import DuplicateIndex, family
from rope_research.model import Decoder, ModelConfig
from rope_research.tokenization.prefix import PrefixCodec
from rope_research.tokenization.train import REVERSIBLE_PREFIX, train_tokenizer


@pytest.mark.parametrize("mode", ["standard", "character", "rescaled"])
def test_cache_and_causality(mode):
    model = Decoder(ModelConfig(vocab=16, width=16, hidden=32, layers=1, mode=mode, scale=2))
    ids = torch.tensor([[1, 3, 4, 5]])
    starts = torch.tensor([[0., 2., 5., 11.]])
    full = model(ids, starts=starts)
    prefix, cache = model(ids[:, :2], starts=starts[:, :2], use_cache=True)
    second = model(ids[:, 2:], starts=starts[:, 2:], cache=cache)
    torch.testing.assert_close(torch.cat((prefix, second), dim=1), full)
    mask = torch.tensor([[True, False, True, True]])
    modified = ids.clone()
    modified[0, 1] = 7
    torch.testing.assert_close(
        model(ids, starts=starts, valid=mask)[:, 2:],
        model(modified, starts=starts, valid=mask)[:, 2:],
    )
    full.sum().backward()
    assert model.embedding.weight.grad is not None


@pytest.mark.parametrize("family", ["bpe", "unigram", "wordpiece"])
def test_prefix_reconstruction(family, tmp_path):
    examples = [
        "\t  def long_identifier():\n    return 1\n",
        "café α λ 3×10⁻⁶ electroencephalography\n",
        "event=OPEN\tsrc=192.0.2.1  status=accepted\n",
    ]
    tokenizer = train_tokenizer(family, examples * 20, 128, tmp_path)
    codec = PrefixCodec(tokenizer, strip_wordpiece=family == "wordpiece")
    for example in examples:
        enc = tokenizer.encode(example)
        assert codec.reconstructs(enc.ids, example)
        assert codec.positions(enc.ids) == [start for start, _ in enc.offsets]
        for n in range(len(enc.ids)):
            assert codec.positions(enc.ids[:n]) == codec.positions(enc.ids)[:n]


def test_greedy_character_cache_matches_prefix_recomputation(tmp_path):
    text = "café α λ: return_identifier\n"
    tokenizer = train_tokenizer("bpe", [text] * 20, 128, tmp_path)
    codec = PrefixCodec(tokenizer)
    prefix = tokenizer.encode(text).ids[:3]
    model = Decoder(ModelConfig(
        vocab=tokenizer.get_vocab_size(), width=16, hidden=32, layers=1, mode="character", scale=2.5,
    ))
    expected = list(prefix)
    with torch.inference_mode():
        for _ in range(4):
            logits = model(torch.tensor([expected]), starts=torch.tensor([codec.positions(expected)]))
            expected.append(int(logits[0, -1].argmax()))
    assert model.generate(prefix, 4, codec=codec) == expected


def test_generated_pairs():
    rows = list(records())
    assert len({r["sha256"] for r in rows}) == len(rows) == 6000
    for left, right in zip(rows[::2], rows[1::2]):
        for key in ("pair_id", "answer", "question", "character_distance", "byte_distance"):
            assert left[key] == right[key]
        for row in (left, right):
            a, b = row["anchor_a"]
            assert row["text"][a:b] == row["answer"]


def test_primary_parameter_count():
    assert sum(parameter.numel() for parameter in Decoder().parameters()) == 5_245_184


def test_long_context_and_causal_prefix():
    model = Decoder(ModelConfig(vocab=16, width=16, hidden=32, layers=1, context=512))
    ids = torch.arange(512).remainder(16)[None]
    with torch.inference_mode():
        torch.testing.assert_close(model(ids)[:, :256], model(ids[:, :256]))
    with pytest.raises(ValueError, match="context"):
        model.generate(ids[0].tolist(), 1)


def test_duplicate_index_and_math_family():
    index = DuplicateIndex()
    text = " ".join(f"word{i}" for i in range(80))
    assert index.add(text) is None
    assert index.add(text.upper()) == "exact"
    assert index.add(text + " extra") == "near"
    assert family("There were 22 items.") == family("There were 30 items.")


def test_reversible_wordpiece_preserves_hash_literals(tmp_path):
    samples = ["#### 23\n", "\t### heading\n", "Compute café λ and return_identifier."] * 20
    tokenizer = train_tokenizer("wordpiece_reversible", samples, 128, tmp_path)
    codec = PrefixCodec(tokenizer, continuation=REVERSIBLE_PREFIX)
    for text in samples[:3]:
        ids = tokenizer.encode(text).ids
        assert codec.reconstructs(ids, text)
        assert tokenizer.decode(ids, False) == text
