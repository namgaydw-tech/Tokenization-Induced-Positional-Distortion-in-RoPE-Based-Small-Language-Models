# Tokenization-Induced Positional Distortion in RoPE SLMs

Reproducible research code for measuring how BPE, WordPiece, and Unigram
tokenization alter relative positional geometry, and for testing
Character-Aligned RoPE (CA-RoPE) against standard and globally rescaled RoPE.

This repository contains research infrastructure, not a chatbot. No claim of
CA-RoPE novelty or superiority is made. Results must come from executable
artifacts and comparable raw-text evaluations.

## Current milestone

Phase I and the bounded smoke-test portion of Phase II are implemented:

- deterministic five-domain generated corpus with document-level splits;
- Parquet output, SHA-256 manifest, UTF-8 and leakage checks;
- matched BPE, WordPiece, and Unigram training;
- character/byte-normalized intrinsic tokenizer measurements;
- standard, fractional character-aligned, and global-rescaling RoPE primitives;
- executable distortion definitions and CPU tests.

## Quick start (PowerShell)

```powershell
$env:PYTHONPATH = "$PWD/src"
python -m pytest -q
python -m rope_research.cli --output D:/RoPE_Research/experiments/smoke-001 --target-bytes 1048576 --vocab-size 1024
```

Large artifacts default to `D:/RoPE_Research`. Override paths with
`ROPE_RESEARCH_ROOT`, `ROPE_DATASETS_DIR`, `ROPE_TOKENIZERS_DIR`,
`ROPE_CHECKPOINTS_DIR`, `ROPE_EXPERIMENTS_DIR`, and `ROPE_CACHE_DIR`.

See [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md),
[EXPERIMENT_REGISTRY.md](EXPERIMENT_REGISTRY.md), and
[reports/VERIFICATION_REPORT.md](reports/VERIFICATION_REPORT.md).

## Phase II–IV commands

```powershell
$env:HF_HOME = 'D:/RoPE_Research/cache/hf'
$env:MPLCONFIGDIR = 'D:/RoPE_Research/cache/matplotlib'
python -m pip install -e '.[dev,research]'
python -m rope_research.data.external D:/RoPE_Research/datasets/external-010
python -m rope_research.benchmark D:/RoPE_Research/datasets/posdist-006/raw.parquet
python -m rope_research.audit --corpus D:/RoPE_Research/datasets/external-010/corpus.parquet --output D:/RoPE_Research/experiments/external-audit --benchmark D:/RoPE_Research/datasets/posdist-006/raw.parquet
python -m rope_research.cuda_probe
```

Run `python -m rope_research.pilot --help` for the bounded trainer. An existing
checkpoint resumes automatically when corpus, tokenizer and options match.
Pass `--stop-after` to test recovery with the same total step budget.
The external manifest reports quota shortfalls and source errors. Inspect it
before interpreting measurements or selecting the gated primary corpus scale.
Artifacts and reproduction notes for the completed runs are indexed in
`EXPERIMENT_REGISTRY.md` and `reports/PRELIMINARY_RESULTS.md`.

