"""Frozen exact-text sets and document-isolated causal windows."""

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from rope_research.data.download import sha256_file
from rope_research.tokenization.prefix import PrefixCodec
from rope_research.tokenization.train import REVERSIBLE_PREFIX

FAMILIES = ("bpe", "wordpiece_reversible", "unigram")


def atomic_json(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_codec(path, family):
    tok = Tokenizer.from_file(str(path))
    return tok, PrefixCodec(tok, continuation=REVERSIBLE_PREFIX if family == FAMILIES[1] else None)


def token_path(root, family):
    return root / family / "tokenizer.json"


def exact(codec, ids, text):
    return codec.unknown not in ids and b"".join(codec.pieces[i] for i in ids) == text.encode()


def freeze(corpus, tokenizers, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(corpus).to_pylist()
    hashes = {f: sha256_file(token_path(tokenizers, f)) for f in FAMILIES}
    valid = {}
    for family in (*FAMILIES, "wordpiece"):
        tok, codec = load_codec(token_path(tokenizers, family), family)
        flags = [
            exact(codec, enc.ids, row["text"])
            for enc, row in zip(tok.encode_batch([r["text"] for r in rows]), rows)
        ]
        valid[family] = flags
    for split in ("train", "validation", "test"):
        groups = {}
        eligible = []
        for i, row in enumerate(rows):
            if row["split"] != split:
                continue
            group = groups.setdefault(row["domain"], Counter())
            group["total"] += 1
            group["raw_bytes"] += row["utf8_bytes"]
            for family, flags in valid.items():
                group[f"{family}_excluded"] += not flags[i]
            if all(valid[family][i] for family in FAMILIES):
                eligible.append(row["sha256"])
                group["common"] += 1
                group["scored_bytes"] += row["utf8_bytes"]
        path = output / f"{split}.json"
        value = {
            "split": split, "corpus_sha256": sha256_file(corpus), "tokenizers_sha256": hashes,
            "eligible": eligible, "coverage": groups,
        }
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"frozen manifest differs: {path}")
        atomic_json(path, value)
        print(split, len(eligible), sum(g["scored_bytes"] for g in groups.values()), flush=True)


@dataclass(frozen=True)
class Window:
    ids: list[int]
    starts: list[int]
    targets: list[int]
    domain: str
    scored_bytes: int
    carried: int
    eos: bool


def windows(ids, starts, sizes, domain, context, overlap=32, *, eos=True):
    """Each target once, with the previous token and up to overlap-1 more inputs."""
    carry = min(overlap, context - 1)
    first = 1
    while first < len(ids):
        left = max(0, first - max(1, carry))
        end = min(len(ids), left + context + 1)
        skip = first - left - 1
        yield Window(
            ids[left:end - 1], starts[left:end - 1], [-100] * skip + ids[first:end],
            domain, sum(sizes[first:end]), skip, eos and end == len(ids),
        )
        first = end


def selected(rows, seed, budget):
    """Deterministic whole-document exposure, with an explicit final overshoot."""
    if not rows or budget <= 0:
        raise ValueError("positive budget and at least one training document required")
    rng = random.Random(seed)
    total = 0
    while total < budget:
        order = list(range(len(rows)))
        rng.shuffle(order)
        for index in order:
            row = rows[index]
            total += row["utf8_bytes"]
            yield row
            if total >= budget:
                break


def load_frozen(corpus, folder, tokenizer, family, split):
    path = Path(folder) / f"{split}.json"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if (frozen["split"] != split or frozen["corpus_sha256"] != sha256_file(corpus)
            or frozen["tokenizers_sha256"][family] != sha256_file(tokenizer)):
        raise ValueError("frozen evaluation input hashes changed")
    eligible = set(frozen["eligible"])
    rows = [r for r in pq.read_table(corpus).to_pylist() if r["split"] == split and r["sha256"] in eligible]
    if len(rows) != len(eligible):
        raise ValueError("frozen record IDs do not match corpus")
    return rows


def encode_rows(rows, tok, codec, context):
    bos, eos = (tok.token_to_id(name) for name in ("[BOS]", "[EOS]"))
    pad = tok.token_to_id("[PAD]")
    for row in rows:
        ids = tok.encode(row["text"], add_special_tokens=False).ids
        if not exact(codec, ids, row["text"]) or set(ids) & {bos, eos, pad}:
            raise ValueError(f"invalid canonical sequence for {row['sha256']}")
        ids = [bos, *ids, eos]
        all_windows = list(windows(
            ids, codec.positions(ids), [len(codec.pieces[i]) for i in ids], row["domain"], context,
        ))
        if sum(w.scored_bytes for w in all_windows) != row["utf8_bytes"]:
            raise ValueError("window byte accounting mismatch")
        yield from all_windows


def fit_scales(rows, tok, codec):
    """Least-squares slope through the document origin on training token starts."""
    characters = tokens = xx = xc = 0
    for row in rows:
        ids = tok.encode(row["text"], add_special_tokens=False).ids
        positions = codec.positions(ids)
        characters += len(row["text"])
        tokens += len(ids)
        for i, start in enumerate(positions):
            # The first raw token follows BOS at input index 1.
            xx += (i + 1) ** 2
            xc += (i + 1) * start
    scale = characters / tokens
    return {"standard": 1.0, "character": scale, "rescaled": scale * xx / xc}
