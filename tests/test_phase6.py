import math

import pytest

from rope_research.benchmark import records
from rope_research.phase6_audit import bpb_domains
from rope_research.phase6_retrieval import baseline, contains, probes


def test_weights_and_macro_are_distinct_estimands():
    rows = {
        "code": {"bytes": 75, "nats": 75 * math.log(2), "bpb": 1.0},
        "math": {"bytes": 25, "nats": 75 * math.log(2), "bpb": 3.0},
        "all": {"bytes": 100, "bpb": 1.5},
    }
    values, weights = bpb_domains(rows)
    assert values == pytest.approx({"byte_weighted": 1.5, "macro": 2, "without_code": 3,
                                   "code": 1, "math": 3})
    assert weights == {"code": 0.75, "math": 0.25}
    rows["all"]["bytes"] += 1
    with pytest.raises(ValueError, match="byte totals"):
        bpb_domains(rows)


def test_control_design_balances_gold_and_preserves_anchor_roles():
    raw = list(records(16))
    rows = list(probes(raw))
    assertion = baseline(rows)
    assert assertion["accuracy"]["lexical_unique"] == 1
    assert assertion["accuracy"]["majority_slot"] == 0.25
    assert all(len(set(s.values())) == 1 for s in assertion["slot_counts"].values())
    for row in rows:
        answer = row["answer"]
        assert row["choices"][row["gold"]] == answer
        assert contains(row["text"], answer)
        assert not contains(row["shuffled"], answer)
        assert not contains(row["no_context"], answer)
        assert row["shuffled"].endswith(row["question"])
