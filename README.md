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

## Phase V real-data experiments

From the repository root, use the existing D: drive CUDA environment.

```powershell
$py = 'D:/RoPE_Research/venvs/phase234/Scripts/python.exe'
$root = 'D:/RoPE_Research/experiments'
$phase = "$root/phase5"
$corpus = 'D:/RoPE_Research/datasets/external-010-final/corpus.parquet'
$benchmark = 'D:/RoPE_Research/datasets/posdist-006-v2/raw.parquet'
$tok = "$root/phase234-external-8192/tokenizers"
$fit = "$phase/frozen/retrieval-256.json"
$shared = @('--corpus', $corpus, '--frozen', "$phase/frozen", '--tokenizer', "$tok/bpe/tokenizer.json")
& $py -m rope_research.phase5 @shared --output "$phase/pilot/standard" --stop-after 25
& $py -m rope_research.phase5 @shared --output "$phase/pilot/standard"
```

Repeating a training command with the same output and options validates its
identity and resumes from the last atomic checkpoint. The first command
above stops after update 25 on a fresh output. Omit the stop option to finish.
The queue consumes the recorded feasibility gate, verified subset manifests
and frozen matrix. Use separate output directories for additional seed sets
and compute-matched runs. Never run two processes on one output directory.

```powershell
$queue = @('--config','configs/experiments/phase5.json','--gate',"$phase/gate.json",'--corpus',$corpus,'--frozen',"$phase/frozen",'--fit',$fit,'--tokenizers',$tok)
& $py -m rope_research.phase5_queue @queue --output "$phase/primary" --benchmark $benchmark --seeds 42 123 2027
# An optional compute-matched queue uses its own directory and explicit FLOP budget.
# & $py -m rope_research.phase5_queue @queue --output "$phase/compute-42" --seeds 42 --flops 100000000000000
```

For a completed checkpoint, invoke `python -m rope_research.phase5_eval --help`
for test BPB and retrieval. The tokenizer family and context must match the
checkpoint. Run `rope_research.phase5_analysis` on a run directory to export
measurement tables and figures.

The separate generated practice corpus is under `$phase/task-practice`.
Use `--init-checkpoint` with the same mode, seed and tokenizer to give
models matched practice exposure in a separately named output tree.
Use `--retrieval-only` for evaluation of task-trained checkpoints. Retain
the external benchmark's unchanged fit manifest and the practice corpus
hash in these runs.

### Completing Phase V and running bounded Phase VI pilots

Use the original `$queue` command above only if the workers have exited.
Check active Python queue, training and evaluation processes as well as
`queue.json`; a worker killed during an app restart can leave a stale
`running` state. The command reuses the same registered seeds and checkpoint paths.

```powershell
$out = 'D:/RoPE_Research/experiments/phase6'
& $py -m rope_research.phase6_audit --root "$phase/primary" --config configs/experiments/phase5.json --frozen "$phase/frozen" --fit $fit --output "$out/audit"
# After the primary queue is complete and no follow-up worker is active:
powershell.exe -NoProfile -File scripts/phase6_after_primary.ps1 -Kind both
```

The audit can run while training and emits a completion ledger. Only a
verified 27-run matrix yields seed-level tables and `results.generated.tex`.
The script runs bounded compute and practice pilots. It holds a filesystem
lock, checks the primary ledger and preserves pretrained checkpoints and
the frozen benchmark. Its optional `-QueueProcessId` waits for one identified
primary process to exit before attempting the gated follow-up.

After reviewing the bounded pilot, the optional secondary matrix command
uses the audited E01 reference cap. This is a separate output directory.

```powershell
& $py -m rope_research.phase5_queue @queue --output "$phase/compute-full" --benchmark $benchmark --seeds 42 123 2027 --flops 232092325183488
```

For a further task-trained run, copy the selected validation budget from
`$out/pilots/practice-selection.json`. Set the family, mode and seed to
match the selected original checkpoint. This example uses seed-42 BPE CA-RoPE.

```powershell
$budget = (Get-Content "$out/pilots/practice-selection.json" -Raw | ConvertFrom-Json).chosen_target_bytes
$practice = "$phase/task-practice"
$dest = "$out/task-extension/E04-s42"
& $py -m rope_research.phase5 --corpus "$practice/corpus.parquet" --frozen "$practice/frozen" --tokenizer "$tok/bpe/tokenizer.json" --output $dest --mode character --seed 42 --bytes $budget --init-checkpoint "$phase/primary/E04-s42/checkpoint.pt"
& $py -m rope_research.phase6_retrieval --benchmark $benchmark --tokenizer "$tok/bpe/tokenizer.json" --checkpoint "$dest/checkpoint.pt" --output "$dest/controls"
```

## Phase VII scientific validation

The study verified 27 original exposure-matched runs, 27 compute-matched runs,
and 45 prospectively registered independent exposure runs. The log-system,
short retrieval and context-length pilots provide bounded follow-up evidence.

- [Results and limitations](reports/PHASE7_RESULTS.md)
- [Reproduction commands and artifact layout](reports/PHASE7_REPRODUCTION.md)
- [Verified experiment registry](EXPERIMENT_REGISTRY.md)
- [Research manuscript](paper/main.tex)
## Bounded foundation and tokenizer verification

The [foundation report](reports/FOUNDATION_VALIDATION.md) records the
smoke rebuild, frozen corpus checks, five-size tokenizer sweep and
independent refit results.
