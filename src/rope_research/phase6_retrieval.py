"""Balanced candidate and context controls, separate from frozen Phase V scoring."""

import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from rope_research.data.download import sha256_file
from rope_research.model import Decoder, ModelConfig
from rope_research.phase5 import batches, losses
from rope_research.phase5_data import atomic_json, load_codec
from rope_research.phase5_eval import greedy_batch, prepare
from rope_research.phase6_audit import csv_table, require


def contains(text, answer):
    return bool(re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text))


def probes(rows):
    strata = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        a, b = row["anchor_a"]
        require(row["text"][a:b] == row["answer"], "gold span does not recover original answer")
        require(row["text"].endswith(row["question"]), "question suffix mismatch")
        strata[row["domain"], row["variant"]].append(row)
    rng = random.Random(6419)
    for stratum, items in sorted(strata.items()):
        require(len({r["answer"] for r in items}) >= 4, f"insufficient distinct answers in {stratum}")
        order = list(range(len(items)))
        rng.shuffle(order)
        for index, selected in enumerate(order):
            row = items[selected]
            answer = row["answer"]
            choices = [answer]
            donor = None
            for offset in range(1, len(items)):
                other = items[order[(index + offset) % len(items)]]
                if other["answer"] not in choices and not contains(row["text"], other["answer"]):
                    choices.append(other["answer"])
                    if donor is None:
                        donor = other
                    if len(choices) == 4:
                        break
            require(len(choices) == 4, "unable to find three absent distractors")
            gold = index % 4
            other_choices = choices[1:]
            rng.shuffle(other_choices)
            other_choices.insert(gold, answer)
            fact, remaining = row["text"].split("\n", 1)
            donor_fact = donor["text"].split("\n", 1)[0]
            # Preserve the original entity/query, but overwrite the fact with the donor's answer.
            # All benchmark facts in each stratum share a fixed template and answer width.
            bad_fact = fact.replace(answer, donor["answer"], 1)
            require(contains(donor_fact, donor["answer"]) and not contains(bad_fact, answer), "bad control")
            yield {
                **row, "choices": other_choices, "gold": gold,
                "shuffled": bad_fact + "\n" + remaining, "no_context": row["question"],
                "donor_slot": other_choices.index(donor["answer"]),
            }


def baseline(rows):
    bins = defaultdict(Counter)
    rng = random.Random(3252)
    hits = Counter()
    for r in rows:
        bins[(r["domain"], r["variant"])][r["gold"]] += 1
        hits["random"] += rng.randrange(4) == r["gold"]
        # Majority position is tied in the balanced design. Use the fixed training-independent tie break.
        hits["majority_slot"] += r["gold"] == 0
        matches = [i for i, answer in enumerate(r["choices"]) if contains(r["text"], answer)]
        hits["lexical_unique"] += matches == [r["gold"]]
    require(all(set(c) == set(range(4)) and max(c.values()) - min(c.values()) <= 1 for c in bins.values()),
            "gold candidate positions are imbalanced")
    return {"count": len(rows), "chance_expectation": 0.25,
            "accuracy": {k: hits[k] / len(rows) for k in ("random", "majority_slot", "lexical_unique")},
            "slot_counts": {f"{d}/{v}": dict(c) for (d, v), c in bins.items()}}


def lengths(rows, tokenizers, output):
    measurements = []
    for family in ("bpe", "wordpiece_reversible", "unigram"):
        tok, codec = load_codec(tokenizers / family / "tokenizer.json", family)
        strata = defaultdict(list)
        for row in rows:
            value = prepare(row, row["choices"], tok, codec, 256)
            if value is None:
                continue
            _, windows = value
            counts = [len(w.targets) - w.carried for w in windows]
            gold = row["gold"]
            strata[row["domain"], row["variant"]].append((
                int(len({len(c.encode()) for c in row["choices"]}) == 1),
                int(len(set(counts)) == 1), counts[gold],
                fmean(n for i, n in enumerate(counts) if i != gold),
                int(counts[gold] == min(counts)),
            ))
        for (domain, variant), group in sorted(strata.items()):
            raw, tokens, gold, distractor, shortest = map(fmean, zip(*group))
            measurements.append({
                "family": family, "domain": domain, "fragmentation_variant": variant, "count": len(group),
                "same_byte_length": raw, "same_token_length": tokens, "gold_mean_tokens": gold,
                "distractor_mean_tokens": distractor, "gold_among_shortest": shortest,
            })
    csv_table(output / "candidate-lengths.csv", measurements)


@torch.inference_mode()
def score(model, tok, codec, data, device):
    pad, eos = (tok.token_to_id(name) for name in ("[PAD]", "[EOS]"))
    outputs = []
    for control in ("text", "no_context", "shuffled"):
        groups = defaultdict(list)
        for row in data:
            value = prepare({**row, "text": row[control]}, row["choices"], tok, codec, model.config.context)
            if value is not None:
                prefix, windows = value
                groups[len(prefix)].append((row, prefix, windows))
        for length, members in groups.items():
            for group in batches(members, 16):
                guesses = greedy_batch(model, [prefix for _, prefix, _ in group], codec, device, eos)
                flat = [w for _, _, windows in group for w in windows]
                nats = []
                for batch in batches(flat, 16):
                    nats.extend(losses(model, batch, pad, device, device.type == "cuda").sum(-1).tolist())
                for i, ((row, _, windows), guess) in enumerate(zip(group, guesses)):
                    scores = nats[4 * i:4 * i + 4]
                    counts = [sum(t != -100 for t in w.targets) for w in windows]
                    raw_bytes = [len(c.encode()) + 2 for c in row["choices"]]
                    gold = row["gold"]
                    donor = row["donor_slot"]
                    outputs.append({
                        "sample_id": row["sample_id"], "domain": row["domain"], "variant": row["variant"],
                        "prompt_tokens": length, "distance": row["character_distance"], "control": control,
                        "gold_slot": gold, "candidate_nll": scores, "candidate_tokens": counts,
                        "candidate_bytes": raw_bytes,
                        "candidate_correct": all(scores[gold] < scores[j] for j in range(4) if j != gold),
                        "candidate_per_token": all(scores[gold] / counts[gold] < scores[j] / counts[j]
                                                   for j in range(4) if j != gold),
                        "candidate_per_byte": all(scores[gold] / raw_bytes[gold] < scores[j] / raw_bytes[j]
                                                  for j in range(4) if j != gold),
                        "shortest_candidate": gold == min(range(4), key=counts.__getitem__),
                        "all_candidates_same_token_length": len(set(counts)) == 1,
                        "exact_match": guess == row["answer"], "prediction": guess,
                        "candidate_donor": all(scores[donor] < scores[j] for j in range(4) if j != donor),
                        "exact_donor": guess == row["choices"][donor],
                    })
    return outputs


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    rows = list(probes(pq.read_table(args.benchmark).to_pylist()))
    evidence = {"benchmark_sha256": sha256_file(args.benchmark), **baseline(rows)}
    if args.tokenizers:
        lengths(rows, args.tokenizers, args.output)
        evidence["candidate_length_sha256"] = sha256_file(args.output / "candidate-lengths.csv")
    if args.checkpoint:
        device = torch.device(args.device)
        if device.type == "cpu":
            torch.set_num_threads(2)
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        identity = state["identity"]
        require(len(state["history"]) == identity["planned_steps"], "checkpoint incomplete")
        require(sha256_file(args.tokenizer) == identity["tokenizer_sha256"], "tokenizer mismatch")
        tok, codec = load_codec(args.tokenizer, identity["family"])
        model = Decoder(ModelConfig(**identity["model"])).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        measurements = score(model, tok, codec, rows, device)
        path = args.output / "controls.parquet"
        pq.write_table(pa.Table.from_pylist(measurements), path, compression="zstd")
        common = set.intersection(*({r["sample_id"] for r in measurements if r["control"] == c}
                                    for c in ("text", "no_context", "shuffled")))
        require(bool(common), "no common fit across controls")
        summary = []
        for control in ("text", "no_context", "shuffled"):
            fit = [r for r in measurements if r["control"] == control]
            for variant in ("all", 0, 1):
                group = [r for r in fit if r["sample_id"] in common and
                         (variant == "all" or r["variant"] == variant)]
                if group:
                    summary.append({"control": control, "fragmentation_variant": variant,
                                    "fit": len(fit), "common": len(group), **{k: fmean(r[k] for r in group)
                                    for k in ("exact_match", "candidate_correct", "candidate_per_token",
                                              "candidate_per_byte", "shortest_candidate",
                                              "all_candidates_same_token_length", "candidate_donor", "exact_donor")}})
        csv_table(args.output / "controls.csv", summary)
        evidence.update(checkpoint_sha256=sha256_file(args.checkpoint),
                        initial_checkpoint_sha256=identity.get("initial_checkpoint_sha256"),
                        common_fit=len(common), measured_sha256=sha256_file(path), controls=summary)
    atomic_json(args.output / "audit.json", evidence)
    print({k: evidence[k] for k in ("count", "accuracy")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--tokenizers", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    main(parser.parse_args())
