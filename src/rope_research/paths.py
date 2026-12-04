"""Configurable artifact paths; defaults keep large files on D:."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResearchPaths:
    root: Path
    datasets: Path
    tokenizers: Path
    checkpoints: Path
    experiments: Path
    cache: Path

    @classmethod
    def from_environment(cls) -> ResearchPaths:
        root = Path(os.getenv("ROPE_RESEARCH_ROOT", "D:/RoPE_Research"))
        return cls(
            root=root,
            datasets=Path(os.getenv("ROPE_DATASETS_DIR", root / "datasets")),
            tokenizers=Path(os.getenv("ROPE_TOKENIZERS_DIR", root / "tokenizers")),
            checkpoints=Path(os.getenv("ROPE_CHECKPOINTS_DIR", root / "checkpoints")),
            experiments=Path(os.getenv("ROPE_EXPERIMENTS_DIR", root / "experiments")),
            cache=Path(os.getenv("ROPE_CACHE_DIR", root / "cache")),
        )

    def create(self) -> None:
        for path in vars(self).values():
            path.mkdir(parents=True, exist_ok=True)

