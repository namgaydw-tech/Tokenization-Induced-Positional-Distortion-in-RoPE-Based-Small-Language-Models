from rope_research.data.integrity import integrity_report
from rope_research.data.synthetic import DOMAINS, generate_documents


def test_generated_corpus_is_balanced_and_integral():
    documents = generate_documents(target_bytes=50_000, seed=7)
    assert {document.domain for document in documents} == set(DOMAINS)
    report = integrity_report(documents)
    assert report["invalid_utf8"] == 0
    assert report["exact_duplicate_groups"] == 0
    assert report["cross_split_leakage_groups"] == []
    sizes = [sum(d.utf8_bytes for d in documents if d.domain == domain) for domain in DOMAINS]
    assert min(sizes) >= 10_000
    assert max(sizes) - min(sizes) < 300


def test_generation_is_deterministic():
    first = generate_documents(target_bytes=10_000, seed=42)
    second = generate_documents(target_bytes=10_000, seed=42)
    assert first == second

