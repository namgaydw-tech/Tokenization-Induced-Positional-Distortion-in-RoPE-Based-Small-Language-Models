"""Integrity and leakage checks that operate at document level."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict

from .synthetic import Document


def normalized_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.casefold()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def integrity_report(documents: list[Document]) -> dict:
    by_sha: dict[str, list[Document]] = defaultdict(list)
    by_normalized: dict[str, list[Document]] = defaultdict(list)
    ids: set[str] = set()
    invalid_utf8 = 0
    for document in documents:
        if document.document_id in ids:
            raise ValueError(f"duplicate document_id: {document.document_id}")
        ids.add(document.document_id)
        try:
            raw = document.text.encode("utf-8", errors="strict")
        except UnicodeError:
            invalid_utf8 += 1
            continue
        if len(raw) != document.utf8_bytes or hashlib.sha256(raw).hexdigest() != document.sha256:
            raise ValueError(f"integrity mismatch: {document.document_id}")
        by_sha[document.sha256].append(document)
        by_normalized[normalized_fingerprint(document.text)].append(document)
    leakage = []
    for group in by_normalized.values():
        splits = {document.split for document in group}
        if len(splits) > 1:
            leakage.append([document.document_id for document in group])
    return {
        "records": len(documents),
        "invalid_utf8": invalid_utf8,
        "exact_duplicate_groups": sum(len(group) > 1 for group in by_sha.values()),
        "normalized_duplicate_groups": sum(len(group) > 1 for group in by_normalized.values()),
        "cross_split_leakage_groups": leakage,
    }

