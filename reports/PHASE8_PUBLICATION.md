# Phase VIII publication evidence and handoff

The final publication package was assembled locally from the Phase VII, foundation and scalability branch tips in their existing ancestry. The package contains an anonymous Springer proceedings draft, the supplementary paper, portable source, the archival figure index and verification records. The public branch carries the audit and figure workflows and this provenance report. Submission and manuscript release require author authorization.

## Scientific evidence

| Evidence | Verified count | Scope |
|---|---:|---|
| Original exposure-matched runs | 27 | Three paired seeds, exploratory |
| Estimated-compute-matched runs | 27 | Three paired seeds, exploratory |
| Independent-seed exposure runs | 45 | Five paired seed blocks across three tokenizer families |
| Bounded log, context and retrieval pilots | 18 | 3, 9 and 6 checkpoints, respectively |
| Foundation vocabulary fits | 20 | Four tokenizer configurations across five sizes |
| Scalability vocabulary fits | 20 | The same grid on the separate 100 MB tokenizer-only corpus |
| Large-corpus fresh fits | 4 | Repeatability diagnostics, apart from the 40 vocabulary fits |
| Inherited measured figure exports | 87 | 80 unique sets by rendered-pixel and source-data identity |

The replicated CA-minus-control effects are −0.0217 BPB versus globally rescaled RoPE and −0.0206 versus standard RoPE. The nominal 95% intervals are [−0.0266, −0.0168] and [−0.0248, −0.0163]. Both comparisons yielded a registered one-sided fixed-sequence exact p-value of 0.03125. The seed is the inferential unit. All 99 core checkpoints had zero greedy exact matches on frozen retrieval. The task-trained positive control did not reach 80%. The Phase VIII scripts use existing artifacts and start no trainers.

## Read-only reproduction

From the repository root with the pinned environment active, supply the artifact root and an empty output directory. The audit reads and hashes the frozen checkpoints, evaluations, benchmarks, registration inputs and both tokenizer study outputs. The figure script renders selected publication panels and copies the approved inherited panels.

```powershell
python scripts/phase8_audit.py D:/RoPE_Research D:/RoPE_Research/publication-final
python scripts/phase8_figures.py D:/RoPE_Research/publication-final/Figures/Selected
python -m pytest -q
python -m ruff check src tests scripts
python -m pip check
```

## Source of record

- Phase VII scientific validation at `e54b2244d3bc16febd2a587f708796136d9e9275`.
- Foundation validation at `345106ae69e96d95dc5dc3b215ada5c962e81264`.
- Scalability validation at `2f6873bd85e3512f84f5dbb29ddc435b5b9e2d97`.
- [Phase VII statistics](PHASE7_RESULTS.md) and [registered plan](../configs/experiments/phase7-replication-plan.md).
- [Foundation report](FOUNDATION_VALIDATION.md) and [scalability report](SCALABILITY_VALIDATION.md).

## IICIT-2027 submission readiness

IICIT specifies Springer LNNS format and Microsoft CMT. The downloads page offers a Springer Word template. The template specifies a 150–250-word abstract and gives sample heading, author and affiliation conventions. The conference lists Springer LNNS proceedings as proposed. Springer provides a proceedings LaTeX2e package. Acceptance of its LaTeX-derived PDF for this venue remains unconfirmed. The public instructions do not settle the page cap, review anonymity, first-round upload formats, venue-specific reference or keyword limits, or how supplementary material is handled. The published deadline checked on 6 December 2026 is 15 December 2026. [Submission instructions](https://www.iicit-conf.com/paper-submission) · [Template downloads](https://www.iicit-conf.com/downloads) · [Conference dates](https://www.iicit-conf.com/) · [Springer proceedings instructions](https://www.springernature.com/in/authors/publish-a-book/step-by-step-conference-proceedings)

The submitted author list would require real names, affiliations, corresponding-author details, author order, contribution and conflict statements, and approval of the AI disclosure and release scope. A title and public repository can identify the authors despite removal of links and names from the manuscript. The publisher expects documented AI use where applicable and requires human verification of generated material. [Springer book publishing policies](https://www.springernature.com/gp/policies/book-publishing-policies)
