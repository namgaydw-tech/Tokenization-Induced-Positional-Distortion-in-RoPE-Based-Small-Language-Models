# Phase VII model and dataset cards

## Model card

The models are seeded 5,245,184-parameter decoder-only Transformers with tied vocabulary output weights, 8,192 vocabulary entries, four layers, four attention heads, width 256 and MLP width 1,024. The core work uses a 256-token attention window, BF16 training and AdamW. Raw prefix code points provide coordinates for CA-RoPE, standard RoPE uses ordinal token positions, and the global control applies a constant scale fitted using training data. Each tokenizer conditions the byte likelihood on its own lossless canonical sequence.

Intended use is evaluating positional geometry and predictive differences within this reproducible small-model study. Short-context generated retrieval is an engineering diagnostic. The models have no instruction-tuning or deployment evaluation. The experiments cover one architecture, a limited English-oriented mix, a single machine, and shared fixed corpora. Paired seeds limit training uncertainty conditional on those corpora. Artifacts may contain data-dependent weights and tokenizer vocabularies. The reproducibility release includes identities and hashes, with model weights and tokenizer files available locally.

## Dataset card

The frozen external corpus combines FineWeb-Edu educational web text, pinned Python repository source, PLOS abstracts, redacted Loghub fixtures and GSM8K material. Each subset uses its assigned provenance, content and source-group hashes. Validation and test BPB use an identical lossless subset across all three tokenizers. Token-weighted model losses are reported against UTF-8 text bytes with EOS losses accounted separately. Source representation varies considerably by bytes and log source system.

The original 6,000-prompt retrieval benchmark is generated and frozen. The independent short positive control uses deterministic programmatic prompts with one-token answer values, two key–value facts and balanced answer identities and candidate positions. Its practice validation uses distinct headers and query cues with the same fact grammar. This measures learning and limited template transfer. The log-only follow-up uses a new tokenizer fitted on HDFS training material and measures redacted, event-template-held-out HDFS separately from Linux and OpenSSH.

## Release scope

The release contains experiment software, aggregate measurements, figures, benchmark specifications, and manifest hashes. It keeps external text, checkpoints, tokenizer vocabularies and private paths or credentials out of public artifacts where they could expose restricted source data. The original upstream attribution and permissions remain applicable to local research use. [Phase IV source provenance](../manifests/phase234-external-corpus.json) · [Loghub research terms](https://github.com/logpai/loghub#-license) · [PLOS text and data mining](https://api.plos.org/text-and-data-mining.html)
