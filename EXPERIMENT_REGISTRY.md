# Experiment Registry

| ID | Stage | Configuration | Status | Evidence |
|---|---|---|---|---|
| ENV-001 | Phase I | Windows/Python/PyTorch/CUDA inventory | COMPLETE | `reports/ENVIRONMENT.md` |
| DATA-SMOKE-001 | Phase I | 1 MiB generated five-domain corpus, seed 2027 | COMPLETE | `manifests/smoke-001-dataset.json` |
| TOK-SMOKE-001 | Phase II smoke | BPE/WP/Unigram, vocab 1,024 | COMPLETE WITH WARNING | `manifests/smoke-001-measurements.json` |
| MATH-001 | Phase I | Distortion definitions and RoPE identity | IMPLEMENTED | CPU tests |
| CUDA-001 | Phase III | Official CUDA 12.8 wheel, FP16/BF16 probe | COMPLETE | `reports/ENVIRONMENT.md` |
| BENCH-006-v2 | Phase II | 6,000 generated paired retrieval prompts | COMPLETE | `benchmarks/DATASET_CARD.md` |
| EXT-010 | Phase II | Five-domain external 10 MB corpus | COMPLETE | `manifests/phase234-external-corpus.json` |
| TOK-EXT-8192 | Phase II | Matched external vocabulary and coverage audit | COMPLETE | `manifests/phase234-tokenizers.json` |
| CUDA-PILOT-001 | Phase IV | 3 × 100-step BPE runs, BF16, seed 42 | COMPLETE | `reports/PRELIMINARY_RESULTS.md` |
| CUDA-RESUME-001 | Phase IV | Resume standard RoPE after step 30 | COMPLETE | Loss and gradient history matched control |
| E01–E09 | Primary | 3 tokenizers × 3 position variants | DEFERRED | External-data training budget and scoring protocol pending |

### Phase V

| ID | Configuration | Evidence |
|---|---|---|
| V-FREEZE | Exact train/validation/test and common retrieval fit | Hashes in `manifests/phase5-pilot.json` |
| V-SWEEP | Context 256 and 512, microbatches 1/2/4/8 | Eight completed measurements |
| V-PILOT | Three matched external BPE runs, 1 MB each | 635 updates per mode |
| V-RESUME | BPE standard, recovery at update 25 | Exact recovery against control |
| V-COMPUTE-CHECK | Small CPU FLOP-limited execution | Five updates under cap |
| V-PRIMARY | E01–E09 for each of 42, 123 and 2027 | Live local state in `D:/RoPE_Research/experiments/phase5/primary/queue.json` |
| E01-s42 | Standard RoPE with BPE, 10 MB exposure | Complete with test and retrieval artifacts in `manifests/phase5-primary-E01-s42.json` |
| V-RESUME-20261205 | Same queue and seeds after desktop restart | Resumed E04-s42 at update 4,400 of 6,192 |
| VI-AUDIT | Primary identities, hashes, exposure, fit and weighting | `D:/RoPE_Research/experiments/phase6/audit` |
| VI-RETRIEVAL-DESIGN | Balanced candidates, answer-span recoverability and length controls | `D:/RoPE_Research/experiments/phase6/retrieval-design` |
| VI-COMPUTE-RECONSTRUCTION | Rebuild E01 executed microbatch shapes | 6,192 steps, 232,092,325,183,488 estimated FLOPs |
| V-PRIMARY-COMPLETE | Nine configurations × seeds 42, 123, 2027 | 27 of 27 complete and verified |
| VI-COMPUTE-GPU | Three tokenizer families under the same 10-TFLOP proxy cap | Completed; actual exposure and tensor-shape audit preserved |
| VI-PRACTICE-GPU | Seed-42 BPE, three modes, two validation budgets, three context controls | Completed; 199,140-byte common budget selected, no exact-match transfer |
| VI-FULL-SECONDARY | Full compute-matched and expanded practice matrices | Not launched; bounded evidence in `manifests/phase6-bounded-pilots.json` |

Status values describe executable state, not scientific validation. Registry
rows are updated only after evidence is preserved.

`TOK-SMOKE-001` warning: canonical WordPiece did not reconstruct held-out text
losslessly under the shared byte-level decoder. No cross-tokenizer likelihood
comparison is authorized from this smoke artifact.

## Phase VII compute and independent replication

| Series | Run identity | Exposure rule | Audit |
|---|---|---|---|
| Original exposure | E01–E09 × 42, 123, 2027 | 10 million raw bytes with whole-document overrun | [27 unchanged bundles](manifests/phase7/exposure-verified-runs.csv) |
| Compute-matched | E01–E09 × 42, 123, 2027 in separate compute root | At most 232,092,325,183,488 padded-shape proxy FLOPs | [27 verified bundles](manifests/phase7/compute-verified-runs.csv), [independent shape replay](manifests/phase7/compute-shapes.csv) |
| Independent exposure | E01–E09 × 314, 2718, 4096, 8191, 10007 in separate replication root | Same 10-million-byte rule as original exposure | [45 verified bundles](manifests/phase7/independent-verified-runs.csv) · [Prospective registration](manifests/phase7/replication-registration.json) |
| Log sensitivity | Seed 42 × three modes, log-only BPE | 800,000-byte threshold | [Three verified checkpoints](manifests/phase7/pilot-verified-runs.csv) |
| Retrieval positive control | Seed 42 × three modes × two objectives | 480 updates and 794,924 raw bytes per run | [Six verified checkpoints](manifests/phase7/pilot-verified-runs.csv) |
| BPE context ablation | Seed 42 × three modes × caps 128, 256, 512 | 1,000,000-byte threshold | [Nine verified checkpoints](manifests/phase7/pilot-verified-runs.csv) |

The log-system sensitivity, short positive retrieval control and context-length ablation are separate bounded series. [Results](reports/PHASE7_RESULTS.md) · [Procedures and commands](reports/PHASE7_REPRODUCTION.md)
## Bounded foundation verification

| Series | Design | Evidence |
|---|---|---|
| Foundation smoke rebuild | 1 MiB target, seed 2027, three 1,024-entry tokenizer configurations | [Smoke measurements](manifests/foundation/smoke-measurements.json) |
| Intrinsic vocabulary sweep | Four tokenizer configurations at each of five vocabulary targets, frozen external train and validation splits | [Fit and geometry manifest](manifests/foundation/vocabulary-sweep.json) |
| Tokenizer repeatability check | Two separate fits per configuration, synthetic smoke train and validation, vocabulary 1,024 | [Serialization, segmentation and ID comparisons](manifests/foundation/tokenizer-repeatability.json) |
## Supplementary scalability validation

| Series | Design | Evidence |
|---|---|---|
| External 100 MB v1 | Five domains and repository, host, DOI, session and math-family isolation | [Audited corpus](manifests/scalability/corpus-audit.json) |
| Full-corpus vocabulary grid | Four tokenizer configurations, five vocabulary sizes, same 75,412,258 training bytes | [Verified fits](manifests/scalability/tokenizer-measurements.json) |
| Fresh tokenizer fits | One additional 1,024-entry fit per family on the same large training partition | [Serialization and held-out token stability](manifests/scalability/tokenizer-measurements.json) |
