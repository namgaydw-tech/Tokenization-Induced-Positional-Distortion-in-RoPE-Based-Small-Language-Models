# Verification Report

This report is populated from executed checks. A status is never upgraded based
only on code inspection.

| Check | Status | Evidence |
|---|---|---|
| Repository initialized on dedicated branch | PASS | Git branch inspection |
| CPU unit suite | PASS | 14 passed in 5.14 s on 2026-12-04 |
| 1 MiB smoke corpus | PASS | 5,026 records; 1,049,219 UTF-8 bytes |
| Corpus integrity and split leakage | PASS | 0 invalid, duplicates, or cross-split groups |
| Three tokenizer smoke training | WARNING | Trained; WordPiece reconstruction failed on all held-out docs |
| Anchor alignment | PASS | 3,207/3,207 pairs aligned across tokenizers |
| Cached rerun determinism | PASS | Measurement SHA-256 identical across consecutive cached reruns |
| GPU unit/smoke tests | BLOCKED | Installed PyTorch is CPU-only |
| Full-source license audit | BLOCKED | Candidate-by-candidate review incomplete |
| Primary experiments | BLOCKED | Pilot gates not met |

Measurement artifact SHA-256:
`D81EC68A1850E54FF412960131E8EFC11D29532BC1357E8DDDD342E90B885641`.
This verifies cache-stable reruns, not clean-room trainer determinism; the latter
remains a documented limitation of the current native trainer path.

## Phase II–IV checks

The Windows CPU and CUDA environments each passed all 26 tests. Ruff passed
on source, tests and scripts. The CUDA environment also passed `pip check`.

| Check | Status | Evidence |
|---|---|---|
| Official CUDA wheel and GPU AMP | PASS | CUDA 12.8, device capability 8.9, FP16/BF16 optimizer steps |
| Decoder parameter count | PASS | 5,245,184 trainable parameters |
| Causality, padding and KV cache | PASS | CPU tests across all three modes |
| CUDA resume reproducibility | PASS | 100 loss and gradient-norm pairs and all 26 final model tensors matched exactly |
| 6,000 generated paired prompts | PASS | 18,000 tokenizer–record alignments across smoke tokenizers |
| External 10 MB quotas and group isolation | PASS | 10,014,676 bytes, 33,064 records, zero exact duplicates or cross-split groups |
| Matched external vocabularies | PASS | 8,192 entries on all families |
| Exact raw reconstruction subset | WARNING | Historical common subset 0; reversible WordPiece common subset 1,943/1,946 |
| Phase V likelihood metric | BLOCKED | Finalize scored text, EOS and context accounting before interpreting BPB |

