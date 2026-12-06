from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

from rope_research.data.external import DuplicateIndex
from rope_research.data.scalability import accept, grouped_split, interleave_code
from rope_research.tokenization.scalability import paired_validation, report_geometry, snapshot


def row(text, group, domain="logs", **kwargs):
    return {"text": text, "group": group, "domain": domain, "sha256": text,
            "source": "fixture", "source_revision": "fixed", "license": "fixture", **kwargs}


def test_log_session_isolation_survives_redacted_template_deduplication():
    same_session = "HDFS:123"
    samples = [row("time=1 event=receiving session=123", same_session),
               row("time=2 event=receiving session=123", same_session),
               row(" TIME=2 event=receiving session=123 ", same_session)]
    counts = Counter()
    collected = list(accept(samples, "logs", 1_000, DuplicateIndex(), set(), counts))
    assert [r["split"] for r in collected] == [grouped_split("logs", same_session)] * 2
    assert counts["normalized_exact"] == 1


def test_code_round_robin_retains_other_languages_before_trimming():
    groups = [row(str(i), "repo-1", "code", language="python", split="train") for i in range(4)]
    groups.append(row("java", "repo-2", "code", language="java", split="validation"))
    assert [r["text"] for r in interleave_code(groups)] == ["0", "java", "1", "2", "3"]


def test_matched_pilot_validation_excludes_seen_text_and_natural_source_groups():
    pilot = [row("unique", "https://seen.example/page", "natural"),
             row("same  text", "https://other.example/page", "natural"),
             row("safe row", "https://clean.example/page", "natural")]
    train = [row("different", "seen.example", "natural"), row("Same text", "train.example", "natural")]
    held, counts = paired_validation(pilot, train)
    assert [r["text"] for r in held] == ["safe row"]
    assert counts["excluded_by_group"] == counts["excluded_by_exact"] == 1


def test_snapshot_projects_and_filters_parquet(tmp_path):
    path = tmp_path / "corpus.parquet"
    pq.write_table(pa.Table.from_pylist([
        row("training", "train-group", utf8_bytes=8, split="train"),
        row("held out", "test-group", utf8_bytes=8, split="test"),
    ]), path)
    assert snapshot(path, "train") == [
        {"domain": "logs", "text": "training", "sha256": "training", "utf8_bytes": 8, "group": "train-group"}
    ]


def test_shared_rate_decomposition_uses_the_same_anchor_pair():
    measured = {
        "id": "sample", "domain": "natural", "group": "host", "lossless": True,
        "tokens": 6, "words": 3, "bytes": 20, "unknown": 0, "used_ids": [0, 1],
        "token_distance": 3, "anchor_tokens": 2, "character_distance": 10, "byte_distance": 20,
    }
    fits = {(1024, name): ({"training_tokens": count, "actual_vocab": 1024}, [measured])
            for name, count in (("bpe", 20), ("wordpiece_reversible", 30), ("unigram", 40))}
    _, outcomes, common = report_geometry({("large_validation", "large"): fits}, 100, 200)
    bpe = {r["calibration"]: r for r in outcomes if r["family"] == "bpe" and r["axis"] == "character"}
    assert common == {"large_validation": 1}
    assert abs(bpe["shared"]["absolute_discrepancy"]) < 1e-12
    assert abs(bpe["specific"]["absolute_discrepancy"] - 1) < 1e-12
