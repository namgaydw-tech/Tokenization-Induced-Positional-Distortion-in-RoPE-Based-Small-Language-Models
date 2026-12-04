"""Bounded, hash-verified downloads with cache reuse."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(
    url: str,
    destination: Path,
    expected_sha256: str,
    max_bytes: int,
    timeout_seconds: int = 60,
) -> Path:
    """Download one pinned object, never accepting excess bytes or a bad hash."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if destination.exists() and sha256_file(destination) == expected_sha256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    digest = hashlib.sha256()
    total = 0
    try:
        with urllib.request.urlopen(url, timeout=timeout_seconds) as response, partial.open("wb") as out:
            while chunk := response.read(min(1024 * 1024, max_bytes + 1 - total)):
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"download exceeds configured maximum of {max_bytes} bytes")
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("SHA-256 mismatch")
        os.replace(partial, destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return destination

