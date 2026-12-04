from rope_research.tokenization.metrics import char_to_byte_offsets, measure_tokenizer
from rope_research.tokenization.train import train_tokenizer


def test_offsets_and_reconstruction_for_all_families(tmp_path):
    texts = [
        "alpha beta café λ\n",
        "def long_identifier_name(x):\n    return x + 1\n",
        "192.0.2.1 session=abc-123\n",
    ] * 20
    for family in ("bpe", "wordpiece", "unigram"):
        tokenizer = train_tokenizer(family, texts, 128, tmp_path / family)
        metrics = measure_tokenizer(tokenizer, texts[:3])
        assert metrics["unknown_rate"] == 0
        if family in {"bpe", "unigram"}:
            assert metrics["reconstruction_failures"] == 0
        else:
            # Canonical WordPiece continuation markers are retained.  With the
            # shared byte-level decoder they can prevent exact reconstruction;
            # the failure must be measured, never silently normalized away.
            assert metrics["reconstruction_failures"] > 0


def test_character_to_byte_offsets_unicode():
    assert char_to_byte_offsets("aλé", [(0, 1), (1, 2), (2, 3)]) == [(0, 1), (1, 3), (3, 5)]

