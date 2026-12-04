# Experiment Registry

| ID | Stage | Configuration | Status | Evidence |
|---|---|---|---|---|
| ENV-001 | Phase I | Windows/Python/PyTorch/CUDA inventory | COMPLETE | `reports/ENVIRONMENT.md` |
| DATA-SMOKE-001 | Phase I | 1 MiB generated five-domain corpus, seed 2027 | COMPLETE | `manifests/smoke-001-dataset.json` |
| TOK-SMOKE-001 | Phase II smoke | BPE/WP/Unigram, vocab 1,024 | COMPLETE WITH WARNING | `manifests/smoke-001-measurements.json` |
| MATH-001 | Phase I | Distortion definitions and RoPE identity | IMPLEMENTED | CPU tests |
| E01–E09 | Primary | 3 tokenizers × 3 position variants | BLOCKED | pilot criteria not yet met |

Status values describe executable state, not scientific validation. Registry
rows are updated only after evidence is preserved.

`TOK-SMOKE-001` warning: canonical WordPiece did not reconstruct held-out text
losslessly under the shared byte-level decoder. No cross-tokenizer likelihood
comparison is authorized from this smoke artifact.

