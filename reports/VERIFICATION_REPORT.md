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

## Phase V

| Check | Result |
|---|---|
| Exact target accounting | PASS, identical validation and test byte denominators across the three families |
| Canonical BPB, EOS, windowing and gradients | PASS, executable unit tests and real-data accounting |
| Full prompt fit | PASS, 6,000 common-fit generated prompts at context 256 |
| Real-data BF16 sweep | PASS, eight context and microbatch configurations |
| Real-data matched pilots | PASS, three modes at 1,000,020 bytes each |
| Real-data restart | PASS, bit-identical final model and per-step measurements against control |
| Compute-budget cap | PASS, bounded CPU run stopped before the first over-budget update |
| Primary release gate | PASS, evidence hash-bound to the corpus, protocol and subsets |
| Primary E01 seed 42 | PASS, 6,192 updates and complete cross-domain test and retrieval artifacts |
| Paired seed inference | PENDING, matched positional runs and replications are queued |

## Phase VI preparation checks

- The primary queue stopped during the desktop restart. Process inspection
  found no worker before the original queue command resumed E04 at its
  saved step 4,400. There was no parallel primary launch.
- The read-only audit binds each completed run to configuration, corpus,
  tokenizer, fit, checkpoint and retrieval hashes. It checks actual exposure,
  per-domain evaluation byte totals and complete retrieval sample IDs.
- The balanced retrieval design passed gold-span recoverability and
  four-position balance checks. Length audits are recorded for all three
  tokenizers.
- E01's forward/backward proxy reconciled exactly with reconstructed
  microbatch shapes. The common-budget GPU speed pilot is a separate check.
- The exposure audit reports live completed and pending runs; the final
  seed tables are gated until all 27 pass verification.
- All 27 exposure-matched checkpoint and evaluation bundles passed.
  The analysis retained separate byte-weighted, five-domain macro and
  no-code estimands, with three-seed uncertainty kept separate from
  benchmark-pair resampling.
- The three bounded BF16 compute pilots respected their common cap. Their
  scored targets, carried inputs, padding and executed shapes reconcile
  with every logged forward/backward proxy.
- The six balanced retrieval evaluations passed their checkpoint and
  benchmark hashes, share 6,000 common-fit prompts under all three context
  conditions, and each contain 18,000 unique prompt-condition records.
  The three practice checkpoints share one training-order hash and
  199,140 raw exposure bytes. Pretrained hashes were unchanged.

## Phase VII compute verification

An independent audit matched all 27 original checkpoint/evaluation pairs to the previously published ledger. The compute-matched queue produced 27 complete and hash-verified bundles. All optimizer-step shape histories reconciled to the padded-shape proxy. The first excluded update in each run would have exceeded the shared cap. The independent exposure plan and artifact contract were recorded before its training queue started. [Comparison report](PHASE7_COMPUTE.md) · [Activation record](../manifests/phase7/replication-registration.json)

All 45 independent exposure bundles passed the frozen identity, checkpoint and evaluation audit. All 18 bounded pilot checkpoints match their reported hashes. Retrieval inference replay reproduced each recorded validation metric and verified the tie and teacher-forced EOS sensitivity. The measured release includes vector figures, validated 300 DPI PNGs and source tables. [Final results](PHASE7_RESULTS.md) · [Release verification](../manifests/phase7/release-verification.json)
## Bounded foundation recheck

The smoke dataset rebuild, frozen external corpus and frozen benchmark
passed logical content and integrity checks. All 20 intrinsic tokenizer
fits reached their requested vocabulary sizes. The common geometry
subset contains 1,087 validation documents. The current trainer
reproduced the BPE smoke artifact, with serialization drift in both
WordPiece configurations and Unigram. See the
[foundation verification report](FOUNDATION_VALIDATION.md) for scope and
reproduction commands.
## Supplementary external scalability

All 387,135 records passed the UTF-8, hash, normalized-duplicate, provenance
and split audit. The original Phase VII checkpoint and evaluation ledgers
were rechecked before acquisition. The supplementary tokenizer fits,
fresh fits and figure inputs have separate hashes. See the
[scalability report](SCALABILITY_VALIDATION.md) for measured results and
scope.
