import json
from types import SimpleNamespace

import pytest

from rope_research.data.download import sha256_file
from rope_research.tokenization.sweep import geometry, run


def test_sweep_rejects_unregistered_corpus_before_creating_output(tmp_path):
    corpus = tmp_path / "corpus.parquet"
    corpus.write_bytes(b"unregistered snapshot")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="corpus differs"):
        run(corpus, "0" * 64, output, [1024])
    assert not output.exists()


def test_sweep_characters_and_bytes_use_same_aligned_token_pair():
    text = "a𐍈bcéxyz"
    held = [{"sha256": "eligible", "domain": "science", "text": text}]
    encoded = [SimpleNamespace(offsets=[(i, i + 1) for i in range(len(text))])]
    rows = geometry(encoded, held, {"eligible"}, (1.0, 2.0))
    character, byte = rows
    assert character["token_distance"] == byte["token_distance"] == 4
    assert character["axis_distance"] == 4
    assert byte["axis_distance"] == 5
    assert character["mean_phase"] == 0
    assert 0 < byte["mean_phase"] < 2
    assert not geometry(encoded, held, set(), (1.0, 2.0))


def test_sweep_rejects_changed_frozen_tokenizer(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.write_bytes(b"frozen corpus")
    digest = sha256_file(corpus)
    output = tmp_path / "output"
    artifact = output / "tokenizers/1024/bpe/tokenizer.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"first artifact")
    (output / "sweep.json").write_text(json.dumps({
        "corpus_sha256": digest,
        "fits": [{"family": "bpe", "requested_vocab": 1024, "tokenizer_sha256": sha256_file(artifact)}],
    }), encoding="utf-8")
    artifact.write_bytes(b"changed artifact")
    with pytest.raises(ValueError, match="changed frozen tokenizer"):
        run(corpus, digest, output, [1024])
