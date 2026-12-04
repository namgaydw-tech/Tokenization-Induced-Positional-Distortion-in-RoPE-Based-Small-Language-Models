"""Generated retrieval benchmark. Raw examples are independent of tokenizers."""

import argparse
import hashlib
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from rope_research.alignment.spans import intersecting_token_indices
from rope_research.mathematics.distortion import phase_discrepancy
from rope_research.tokenization.metrics import char_to_byte_offsets

TASKS = {
    "natural": ("associative_retrieval", "A catalog entry assigns {key} the value {answer}.",
                "What value did the catalog assign to {key}?"),
    "code": ("identifier_copying", "name_for_{key} = '{answer}'",
             "Copy the string assigned to name_for_{key}."),
    "science": ("abbreviation_resolution", "{key} stands for {answer} in this study.",
                "What does {key} stand for in this study?"),
    "logs": ("event_correlation", "event=OPEN session={key} status={answer}",
             "event=CLOSE session={key}; retrieve the OPEN status."),
    "math": ("variable_binding", "Let {key} = {answer}.",
             "Evaluate {key}."),
    "synthetic": ("needle_retrieval", "Needle {key}: {answer}",
                  "Find the value stored at needle {key}."),
}


def records(per_domain=1000, seed=2027):
    if per_domain < 2 or per_domain % 2:
        raise ValueError("per-domain count must be a positive even number")
    rng = random.Random(seed)
    for domain, (task, fact, query) in TASKS.items():
        for index in range(per_domain // 2):
            pair = f"{domain}-{index:06d}"
            key = f"k{rng.randrange(10**9):09d}"
            number = rng.randrange(10**6, 10**7)
            answer = {
                "science": f"calibration series {number}",
                "logs": f"state_{number}",
            }.get(domain, str(number))
            statement = fact.format(key=key, answer=answer)
            question = query.format(key=key)
            count = 1 + index % 20
            # The two distractors have the same character and byte length.
            for variant, word in enumerate(("ordinary", "x7_Q9-z!")):
                prompt = f"{statement}\n" + (word + "\n") * count + question
                a = (statement.index(answer), statement.index(answer) + len(answer))
                start = prompt.rindex(key)
                b = (start, start + len(key))
                byte_a, byte_b = char_to_byte_offsets(prompt, [a, b])
                yield {
                    "sample_id": f"{pair}-{variant}", "pair_id": pair, "variant": variant,
                    "domain": domain, "task": task, "source": "generated",
                    "source_revision": "posdist-bench-v2", "template_family": f"eval-v2-{task}",
                    "split": "test", "seed": seed, "text": prompt, "question": question,
                    "answer": answer, "characters": len(prompt), "utf8_bytes": len(prompt.encode()),
                    "anchor_a": list(a), "anchor_b": list(b), "byte_anchor_a": list(byte_a),
                    "byte_anchor_b": list(byte_b), "character_distance": b[0] - a[0],
                    "byte_distance": byte_b[0] - byte_a[0], "difficulty": count,
                    "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                }


def derive(rows, tokenizer, tokenizer_id, scale):
    unknown = tokenizer.token_to_id("[UNK]")
    for row in rows:
        encoding = tokenizer.encode(row["text"], add_special_tokens=False)
        first = intersecting_token_indices(encoding.offsets, *row["anchor_a"])
        second = intersecting_token_indices(encoding.offsets, *row["anchor_b"])
        distance = second[0] - first[0] if first and second else None
        phase = None if distance is None else phase_discrepancy(
            distance, row["character_distance"], scale, 64
        ).tolist()
        yield {
            "sample_id": row["sample_id"], "tokenizer": tokenizer_id, "ids": encoding.ids,
            "offsets": [list(x) for x in encoding.offsets], "token_distance": distance,
            "byte_offsets": char_to_byte_offsets(row["text"], encoding.offsets),
            "anchor_a_tokens": first, "anchor_b_tokens": second,
            "context_tokens": len(encoding.ids), "anchor_a_fragmentation": len(first),
            "tokens_per_character": len(encoding.ids) / row["characters"],
            "bytes_per_token": row["utf8_bytes"] / max(1, len(encoding.ids)),
            "unknown_rate": encoding.ids.count(unknown) / max(1, len(encoding.ids)),
            "reconstruction_valid": tokenizer.decode(encoding.ids, False) == row["text"],
            "phase_by_frequency": phase, "reference_scale": scale,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-domain", type=int, default=1000)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(list(records(args.per_domain))), args.output, compression="zstd")
