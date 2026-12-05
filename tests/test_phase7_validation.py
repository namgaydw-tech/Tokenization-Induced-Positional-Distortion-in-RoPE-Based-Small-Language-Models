from rope_research.phase7_analysis import one_sided
from rope_research.phase7_logs import split_logs


def test_replication_exact_lower_tail_respects_seed_resolution():
    all_lower = one_sided([-0.010, -0.021, -0.013, -0.018, -0.016])
    mixed = one_sided([-0.010, 0.001, -0.013, -0.018, -0.016])
    assert all_lower["p_exact_lower"] == 1 / 32
    assert all_lower["nominal_t_ci95"][1] < 0
    assert mixed["p_exact_lower"] >= 2 / 32
    assert one_sided([0.0] * 5)["p_exact_lower"] == 1


def test_hdfs_log_split_excludes_every_record_in_cross_template_session():
    def record(idx, event, session):
        return {"sha256": str(idx), "text": f"event={event} session={session:016x}", "group": "HDFS"}

    rows = [
        record(1, "Receiving block", 1), record(2, "Verification succeeded", 1),
        record(3, "Verification succeeded", 2), record(4, "Deleting block", 3),
        record(5, "Received block", 4),
    ]
    split, purged, _ = split_logs(rows)
    assert purged == 2
    assert {r["sha256"]: r["split"] for r in split} == {"3": "validation", "4": "test", "5": "train"}
