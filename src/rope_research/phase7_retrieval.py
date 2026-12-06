"""Short, balanced associative retrieval as a separate engineering positive control."""

import argparse
import hashlib
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

import torch

from rope_research.data.download import sha256_file
from rope_research.model import Decoder, ModelConfig
from rope_research.phase5 import batches, gpu_status, losses
from rope_research.phase5_analysis import plot
from rope_research.phase5_data import Window, atomic_json, exact, load_codec
from rope_research.phase6_audit import csv_table, require

KEYS = ("alpha", "beta")
PALETTE = (" red", " blue", " green", " gold", " black", " white", " A", " B", " C", " D")


def palette(tok, codec):
    valid = [word for word in PALETTE if len(e := tok.encode(word, add_special_tokens=False).ids) == 1
             and exact(codec, e, word)]
    require(len(valid) >= 4, "frozen tokenizer lacks four distinct one-token answers")
    return valid[:4]


def prompt(words, index, rng, *, length, fragmented, validation):
    gold = index % 4
    other = rng.choice([i for i in range(4) if i != gold])
    queried = rng.randrange(2)
    facts = [(KEYS[queried], words[gold]), (KEYS[1 - queried], words[other])]
    rng.shuffle(facts)
    prefix = "Ledger excerpt\n" if validation else "Catalog record\n"
    question = "Lookup" if validation else "Query"
    separator = "x7_Q9-z!" if fragmented else "ordinary"
    text = prefix + "".join(key + ":" + value + "\n" for key, value in facts)
    text += (separator + "\n") * length + question + " " + KEYS[queried] + " ="
    # Recover both the requested key and its displayed value from the input.
    require(dict(facts)[KEYS[queried]] == words[gold] and any(
        line == KEYS[queried] + ":" + words[gold] for line in text.splitlines()
    ), "gold value is not recoverable")
    return text, words[gold], gold


def window(tok, codec, text, answer, *, answer_only):
    bos, eos = (tok.token_to_id(k) for k in ("[BOS]", "[EOS]"))
    p = tok.encode(text, add_special_tokens=False).ids
    tokens = tok.encode(text + answer, add_special_tokens=False).ids
    require(tokens[:len(p)] == p and len(tokens) == len(p) + 1 and exact(codec, tokens, text + answer),
            "positive-control boundary must have exactly one stable answer token")
    ids = [bos, *tokens]
    target = [*tokens, eos]
    if answer_only:
        target[:len(p)] = [-100] * len(p)
    win = Window(ids, codec.positions(ids), target, "retrieval", len((text + answer).encode()), 0, True)
    return win, [bos, *p], tokens[-1]


def compile_data(tok, codec, steps, micro):
    words = palette(tok, codec)
    rng = random.Random(71103)
    updates, exposure = [], 0
    sha = hashlib.sha256()
    for step in range(steps):
        group = []
        stage = (0, 4, 12)[min(2, step * 3 // steps)]
        for i in range(micro):
            text, answer, _ = prompt(words, step * micro + i, rng, length=stage,
                                     fragmented=bool((step + i) % 2), validation=False)
            record = window(tok, codec, text, answer, answer_only=False)
            exposure += record[0].scored_bytes
            piece = (text + answer).encode()
            sha.update(len(piece).to_bytes(8, "big"))
            sha.update(piece)
            group.append(record[0])
        updates.append(group)
    rng = random.Random(71204)
    validation = []
    ids = [tok.encode(word, add_special_tokens=False).ids[0] for word in words]
    for length in (0, 4, 12):
        for frag in (False, True):
            for i in range(64):
                text, answer, gold = prompt(words, i, rng, length=length, fragmented=frag, validation=True)
                win, pref, answer_id = window(tok, codec, text, answer, answer_only=True)
                require(ids[gold] == answer_id, "answer ID changed with context")
                # Cyclic rotations independent of gold, with all correct positions equally frequent.
                rotate = (i // 4) % 4
                choice = ids[rotate:] + ids[:rotate]
                validation.append((length, frag, pref, answer_id, choice, win))
    for length in (0, 4, 12):
        for frag in (False, True):
            subset = [row for row in validation if row[:2] == (length, frag)]
            require(Counter(r[4].index(r[3]) for r in subset) == dict.fromkeys(range(4), 16),
                    "correct candidate positions are not balanced within condition")
            require(Counter(r[3] for r in subset) == dict.fromkeys(ids, 16),
                    "answer identities are not balanced within condition")
    return updates, validation, exposure, sha.hexdigest(), words


@torch.inference_mode()
def measure(model, validation, codec, eos, device, *, audit=False):
    model.eval()
    groups, metrics = defaultdict(list), defaultdict(list)
    for row in validation:
        groups[len(row[2])].append(row)
    for rows in groups.values():
        for batch in batches(rows, 16):
            ids = torch.tensor([r[2] for r in batch], device=device)
            positions = torch.tensor([codec.positions(r[2]) for r in batch], device=device)
            choices = torch.tensor([r[4] for r in batch], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, cache = model(ids, starts=positions, use_cache=True)
                last = logits[:, -1]
                greedy = last.argmax(-1)
                candidate_logits = last.gather(1, choices)
                candidate = choices.gather(1, candidate_logits.argmax(-1, keepdim=True))[:, 0]
                next_coords = torch.tensor([
                    codec.positions([*row[2], guess])[-1:]
                    for row, guess in zip(batch, greedy.tolist())
                ], device=device)
                follow = model(greedy[:, None], starts=next_coords, cache=cache)[:, -1].argmax(-1)
                diagnostics = [()] * len(batch)
                if audit:
                    gold = torch.tensor([[r[3]] for r in batch], device=device)
                    true_coords = torch.tensor([codec.positions([*r[2], r[3]])[-1:] for r in batch],
                                               device=device)
                    true_next = model(gold, starts=true_coords, cache=cache)[:, -1].argmax(-1)
                    at_top = candidate_logits == candidate_logits.max(-1, keepdim=True).values
                    correct_at_top = (at_top & (choices == gold)).any(-1)
                    ties = at_top.sum(-1)
                    diagnostics = list(zip((ties > 1).tolist(), correct_at_top.tolist(),
                                           (correct_at_top / ties).tolist(), (true_next == eos).tolist()))
            for row, g, c, follow_id, extra in zip(batch, greedy.tolist(), candidate.tolist(),
                                                   follow.tolist(), diagnostics):
                mark = (float(c == row[3]), float(g == row[3]), float(g == row[3] and follow_id == eos),
                        float(g == eos), float(follow_id == eos), len(row[2]), *extra)
                metrics[row[0], row[1]].append(mark)
    model.train()
    results = []
    for (length, flag), rows in sorted(metrics.items()):
        record = {"distractors": length, "fragmented": flag, "count": len(rows),
                  "candidate": fmean(r[0] for r in rows), "greedy_first": fmean(r[1] for r in rows),
                  "greedy_eos_exact": fmean(r[2] for r in rows), "first_eos": fmean(r[3] for r in rows),
                  "second_eos": fmean(r[4] for r in rows), "mean_prompt_tokens_with_bos": fmean(r[5] for r in rows)}
        if audit:
            record.update({"tied_candidate_max": fmean(r[6] for r in rows),
                           "optimistic_tie_credit": fmean(r[7] for r in rows),
                           "uniform_tie_credit": fmean(r[8] for r in rows),
                           "eos_after_teacher_forced_gold": fmean(r[9] for r in rows)})
        results.append(record)
    return results


def audit_checkpoint_predictions(args):
    from rope_research.phase6_audit import read

    device = torch.device(args.device)
    registered = read(args.output / "results.json")["runs"]
    tok, codec = load_codec(args.tokenizer, "bpe")
    _, validation, exposure, order, _ = compile_data(tok, codec, args.steps, args.micro)
    measures = []
    for result in registered:
        mode, objective = result["architecture"]["mode"], result["objective"]
        path = args.output / f"{mode}-{objective}" / "checkpoint.pt"
        require(result["tokenizer_sha256"] == sha256_file(args.tokenizer)
                and result["checkpoint_sha256"] == sha256_file(path)
                and result["order_sha256"] == order and result["raw_bytes"] == exposure
                and result["device"] == args.device, "positive-control audit identity changed")
        state = torch.load(path, weights_only=True, map_location="cpu")
        require(all(state["identity"][k] == result[k] for k in state["identity"]), "retrieval identity mismatch")
        model = Decoder(ModelConfig(**state["identity"]["architecture"])).to(device)
        model.load_state_dict(state["model"])
        audited = measure(model, validation, codec, tok.token_to_id("[EOS]"), device, audit=True)
        for new, old in zip(audited, result["validation"], strict=True):
            require(all(new[k] == v for k, v in old.items()), "positive-control scoring replay differs")
            measures.append({"mode": mode, "objective": objective, **new})
    csv_table(args.output / "prediction-audit.csv", measures)


def run(args):
    require(args.steps > 0 and args.micro > 0, "positive step and microbatch budget required")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    amp = device.type == "cuda"
    tok, codec = load_codec(args.tokenizer, "bpe")
    eos, pad = (tok.token_to_id(k) for k in ("[EOS]", "[PAD]"))
    updates, validation, exposure, order, words = compile_data(tok, codec, args.steps, args.micro)
    results = []
    args.output.mkdir(parents=True, exist_ok=True)
    scale = exposure / sum(len(w.ids) - 1 for g in updates for w in g)
    xx = sum(i*i for g in updates for w in g for i in range(len(w.ids)))
    xy = sum(i*c for g in updates for w in g for i, c in enumerate(w.starts))
    scales = {"standard": 1, "character": scale, "rescaled": scale * xx / xy}
    curves = {}
    for mode, position_scale in scales.items():
        for objective in ("answer", "full"):
            label = f"{mode}-{objective}"
            path = args.output / label
            path.mkdir(exist_ok=True)
            cfg = ModelConfig(mode=mode, scale=position_scale)
            torch.manual_seed(42)
            model = Decoder(cfg).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=amp)
            checkpoint = path / "checkpoint.pt"
            identity = {"architecture": vars(cfg), "objective": objective, "seed": 42,
                        "steps": args.steps, "micro": args.micro, "order_sha256": order,
                        "device": args.device, "tokenizer_sha256": sha256_file(args.tokenizer)}
            history = []
            if checkpoint.exists():
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                require(state["identity"] == identity, "positive-control checkpoint identity changed")
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["optim"])
                history = state["history"]
            if amp:
                torch.cuda.reset_peak_memory_stats()
            curve = [(r["step"], r["nll"], r["targets"]) for r in history]
            for i in range(len(history), len(updates)):
                t = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                group = updates[i]
                if objective == "answer":
                    group = [Window(w.ids, w.starts, [-100] * (len(w.targets) - 2) + w.targets[-2:],
                                    w.domain, w.scored_bytes, 0, True) for w in group]
                targets = sum(sum(y != -100 for y in w.targets) for w in group)
                loss = losses(model, group, pad, device, amp).sum() / targets
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                require(torch.isfinite(loss).item() and math.isfinite(norm),
                        "nonfinite positive-control update")
                opt.step()
                history.append({"step": i + 1, "nll": float(loss.detach()), "targets": targets,
                                "grad_norm": norm, "seconds": time.perf_counter() - t})
                curve.append((i + 1, history[-1]["nll"], targets))
                if (i + 1) % 80 == 0 or i + 1 == len(updates):
                    status = gpu_status() if amp else {}
                    history[-1].update(status)
                    history[-1]["practice_validation"] = measure(model, validation, codec, eos, device)
                    tmp = checkpoint.with_suffix(".partial")
                    torch.save({"identity": identity, "model": model.state_dict(), "optim": opt.state_dict(),
                                "history": history}, tmp)
                    tmp.replace(checkpoint)
                    require(status.get("temperature_c", 0) < 82, "positive-control thermal stop")
                    print(label, i + 1, "/", len(updates), flush=True)
            checks = measure(model, validation, codec, eos, device)
            candidate = fmean(r["candidate"] for r in checks)
            stats = {
                **identity, "raw_bytes": exposure, "answer_tokens": words, "validation": checks,
                "candidate": candidate, "greedy_eos_exact": fmean(r["greedy_eos_exact"] for r in checks),
                "threshold": 0.8, "pass_candidate_gate": candidate >= 0.8,
                "seconds": sum(r["seconds"] for r in history), "checkpoint_sha256": sha256_file(checkpoint),
                "peak_allocated_this_segment": torch.cuda.max_memory_allocated() if amp else 0,
            }
            atomic_json(path / "result.json", stats)
            csv_table(path / "learning.csv", [{k: r[k] for k in ("step", "nll", "targets", "grad_norm", "seconds")}
                                            for r in history])
            results.append(stats)
            curves[label] = curve
    csv_table(args.output / "validation.csv", [
        {"mode": r["architecture"]["mode"], "objective": r["objective"], **x}
        for r in results for x in r["validation"]
    ])
    learning = []
    for result in results:
        mode, objective = result["architecture"]["mode"], result["objective"]
        state = torch.load(args.output / f"{mode}-{objective}" / "checkpoint.pt",
                           map_location="cpu", weights_only=True)
        for stat in state["history"]:
            learning.extend({"mode": mode, "objective": objective, "step": stat["step"], **r}
                            for r in stat.get("practice_validation", []))
    csv_table(args.output / "validation-learning.csv", learning)
    plot(args.output, "positive-control-learning-curves", curves, "Training nats per supervised target", True)
    plot(args.output, "positive-control-competence", {
        label: [(int(r["step"]), fmean(x["candidate"] for x in learning
                                     if x["step"] == r["step"] and x["mode"] == r["mode"]
                                     and x["objective"] == r["objective"]), 384)
                for r in learning if f'{r["mode"]}-{r["objective"]}' == label
                and r["distractors"] == 0 and not r["fragmented"]]
        for label in curves
    }, "Practice validation candidate accuracy", True)
    atomic_json(args.output / "results.json", {"runs": results, "chance": 0.25,
                                             "majority_choice": 0.25, "prompt_lookup_oracle": 1.0,
                                             "validation_templates": "Ledger excerpt / Lookup",
                                             "training_templates": "Catalog record / Query"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--micro", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    (audit_checkpoint_predictions if args.audit_only else run)(args)
