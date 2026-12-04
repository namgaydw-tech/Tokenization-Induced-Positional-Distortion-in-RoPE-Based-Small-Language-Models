import hashlib

import pytest

from rope_research.data.download import download_verified


def test_verified_file_download_and_cache(tmp_path):
    source = tmp_path / "source.txt"
    source.write_bytes("café λ\n".encode())
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    target = tmp_path / "cache" / "target.txt"
    assert download_verified(source.as_uri(), target, expected, 100) == target
    assert target.read_bytes() == source.read_bytes()
    source.unlink()
    assert download_verified("file:///missing", target, expected, 100) == target


def test_download_rejects_size_and_hash(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"12345")
    with pytest.raises(ValueError, match="exceeds"):
        download_verified(source.as_uri(), tmp_path / "large.bin", "0" * 64, 4)
    with pytest.raises(ValueError, match="SHA-256"):
        download_verified(source.as_uri(), tmp_path / "bad.bin", "0" * 64, 10)

