"""Train and use separate local server voice and coherence scores for TomCatGPT."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

import torch
from torch import nn
from torch.nn import functional as F

import lm_ab_review as preferences
import lm_reply_judge as v2
from lm_tokenizer import Tokenizer
from lm_train import save_checkpoint, sha256_file

OUT = v2.OUT / "judge_v3.pt"
BASE = v2.OUT / "judge_v2.pt"
WORD = re.compile(r"[\w']+", re.UNICODE)
REGISTER = {
    "bc": "because", "cuz": "because", "fr": "seriously", "gonna": "going to",
    "gotta": "need to", "idk": "I am unsure", "iirc": "if I recall correctly",
    "im": "I am", "imo": "in my opinion", "kinda": "somewhat", "lemme": "let me",
    "nah": "no", "pls": "please", "rn": "at present", "thx": "thank you",
    "u": "you", "ur": "your", "wanna": "want to", "yall": "you all", "y'all": "you all",
    "yeah": "yes", "yep": "yes", "yup": "yes",
}
INCOMPLETE = {"and", "because", "but", "if", "since", "the", "until", "with"}


def formal_variants(text):
    """Weak register contrasts that retain most of the member's wording."""
    expanded = WORD.sub(lambda m: REGISTER.get(m[0].lower(), m[0]), text)
    if expanded != text:
        yield expanded
    if len(text.split()) >= 4:
        ending = text.rstrip(".?!")
        yield "For your information, " + ending[0].lower() + ending[1:] + "."


def coherence_variants(text, unrelated, rng):
    words = list(re.finditer(r"\S+", text))
    if len(words) >= 4:
        word = rng.choice(words[1:-1])
        n = rng.choice((2, 3, 4))
        yield "stutter", text[:word.end()] + (" " + word[0]) * n + text[word.end():]
    cuts = [w.end() for w in words[2:-2] if w[0].lower() in INCOMPLETE]
    if cuts:
        yield "truncated", text[:rng.choice(cuts)]
    if len(words) >= 4 and len(unrelated.split()) >= 3:
        yield "aside", f"{text} ({' '.join(unrelated.split()[:rng.randint(3, 5)])})"


def source_groups(tokenizer, seed):
    train, _ = v2.load_examples(tokenizer, 256)
    groups = defaultdict(list)
    for e in train:
        if not {"<photo>", "<img>"}.intersection(e["reply"]):
            groups[e["prompt"]].append(e)
    grouped = [rows for rows in groups.values() if any(row["source"] == "real" for row in rows)]
    random.Random(seed).shuffle(grouped)
    # Separate prompt clusters for head selection, in addition to the existing held-out sets.
    pivot = max(1, len(grouped) // 8)
    return grouped[pivot:], grouped[:pivot]


def make_pairs(groups, kind, rng):
    pairs = []
    real_text = [rows[0]["item"]["real"] for rows in groups]
    for i, rows in enumerate(groups):
        item = rows[0]["item"]
        real = next(row for row in rows if row["source"] == "real")
        if kind == "voice":
            if v2.j.unsuitable(item["real"]) or not WORD.search(item["real"]):
                continue
            for formal in formal_variants(item["real"]):
                pairs.append((item, item["real"], formal, "register"))
            continue

        if real["mean"] >= 2 and not v2.j.unsuitable(item["real"]):
            other = rng.randrange(len(groups) - 1)
            if other >= i:
                other += 1
            for category, corrupt in coherence_variants(item["real"], real_text[other], rng):
                pairs.append((item, real["reply"], corrupt, category))
        goods = [row for row in rows if row["decision"] == "keep"]
        rng.shuffle(goods)
        for chosen in goods[:2]:
            length = len(chosen["reply"])
            bad = [row for row in rows if row["decision"] == "reject"
                   and abs(len(row["reply"]) - length) <= max(2, length * .25)]
            if bad:
                pairs.append((item, chosen["reply"], rng.choice(bad)["reply"], "panel"))
    rng.shuffle(pairs)
    return pairs


def encode(tokenizer, item, reply, kind):
    if isinstance(reply, str):
        reply = v2.reply_tokens(tokenizer, item, reply)
    if kind == "voice":
        item = {**item, "context": [{"s": item["re"], "text": ""}]}
    ids, start, end = v2.encode(tokenizer, item, reply, 256)
    return {"ids": ids, "start": start, "end": end}


@torch.no_grad()
def representations(lm, examples, pad, device):
    # Deduplication reduces repeat encodes of the same member reply and verified quiz answers.
    unique, lookup, order = [], {}, []
    for e in examples:
        key = (tuple(e["ids"]), e["start"], e["end"])
        if key not in lookup:
            lookup[key] = len(unique)
            unique.append(e)
        order.append(lookup[key])
    sorted_indices = sorted(range(len(unique)), key=lambda i: len(unique[i]["ids"]))
    sorted_rows = [unique[i] for i in sorted_indices]
    out = torch.empty((len(unique), lm.cfg.width * 2), dtype=torch.float32)
    for g, ids, start, end, _ in v2.batches(sorted_rows, 48, device, pad):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            vectors = v2.reply_representation(lm, ids, start, end)
        out[[sorted_indices[i] for i in g]] = vectors.float().cpu()
    return out[order]


def make_head(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.GELU(), nn.Dropout(0.1), nn.Linear(96, 1))


def pair_tensors(pairs, kind, backbone, tokenizer, device):
    examples = [encode(tokenizer, item, reply, kind) for item, positive, negative, _ in pairs
                for reply in (positive, negative)]
    x = representations(backbone, examples, tokenizer.id["<pad>"], device)
    y = torch.tensor([1., 0.] * len(pairs))
    return x, y


def train_head(train, selection, kind, backbone, tokenizer, device):
    print(json.dumps({"stage": "features", "axis": kind, "train_pairs": dict(Counter(x[3] for x in train)),
                      "selection_pairs": dict(Counter(x[3] for x in selection))}), flush=True)
    x, y = pair_tensors(train, kind, backbone, tokenizer, device)
    val, _ = pair_tensors(selection, kind, backbone, tokenizer, device)
    model = make_head(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    best_acc, best = -1., None
    for epoch in range(1, 9):
        model.train()
        for batch in torch.randperm(len(train)).split(128):
            indices = torch.stack((2 * batch, 2 * batch + 1), dim=1)
            pred = model(x[indices]).squeeze(-1)
            # The pair loss teaches relative order. The auxiliary loss anchors the score scale.
            loss = F.softplus(pred[:, 1] - pred[:, 0]).mean()
            loss = loss + .25 * F.binary_cross_entropy_with_logits(pred, y[indices])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = model(val).flatten()
        good = (p[0::2] > p[1::2]).tolist()
        by_kind = {category: [ok for ok, pair in zip(good, selection, strict=True) if pair[3] == category]
                   for category in {pair[3] for pair in selection}}
        scores = {cat: sum(rows) / len(rows) for cat, rows in sorted(by_kind.items())}
        acc = sum(scores.values()) / len(scores)
        print(json.dumps({"stage": "select", "axis": kind, "epoch": epoch, "mean": acc, "by_kind": scores}),
              flush=True)
        if acc > best_acc:
            best_acc = acc
            best = {"state": {key: value.clone() for key, value in model.state_dict().items()},
                    "epoch": epoch, "selection_accuracy": scores,
                    "train_pairs": len(train), "selection_pairs": len(selection)}
    return best


def runtime(device):
    tokenizer = Tokenizer.load(v2.j.CORPUS / "tokenizer_6000.json")
    backbone = v2.load_judge(BASE, tokenizer, device).requires_grad_(False)
    return backbone, tokenizer


class ReplyQuality:
    """Frozen TomCat representations with two independently trained heads."""

    def __init__(self, path, device):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["base_sha256"] != sha256_file(BASE):
            raise ValueError("Judge v3 needs the same v2 backbone used to train its heads")
        self.backbone, self.tokenizer = runtime(device)
        self.device = device
        self.heads = {}
        for kind, head in saved["heads"].items():
            model = make_head(self.backbone.lm.cfg.width * 2).eval()
            model.load_state_dict(head["state"])
            self.heads[kind] = model

    @torch.no_grad()
    def score(self, candidates, kind):
        examples = [encode(self.tokenizer, item, reply, kind) for item, reply in candidates]
        x = representations(self.backbone.lm, examples, self.tokenizer.id["<pad>"], self.device)
        return (self.heads[kind](x).flatten().sigmoid() * 3).tolist()


def ranking_grade(base, voice, coherence, grounding):
    """Keep the old broad quality grade as an anchor while testing the new scores."""
    if grounding["status"] == "contradicted":
        return min(base, .5)
    grade = .55 * base + .10 * voice + .35 * coherence
    if grounding["status"] == "supported":
        grade += .20
    return min(grade, 3.)


class Judge:
    def __init__(self, checkpoint, device):
        from lm_reply_grounding import GroundingChecker

        self.quality = ReplyQuality(checkpoint, device)
        self.grounding = GroundingChecker(device)

    def score(self, candidates, baseline=None):
        quality = self.quality
        if baseline is None:
            examples = []
            for item, text in candidates:
                reply = v2.reply_tokens(quality.tokenizer, item, text)
                e = encode(quality.tokenizer, item, reply, "coherence")
                examples.append({**e, "item": item, "reply": reply})
            baseline = v2.predict(quality.backbone, examples, quality.device, quality.tokenizer.id["<pad>"], size=32)
        voice = quality.score(candidates, "voice")
        coherence = quality.score(candidates, "coherence")
        grounding = self.grounding.score(candidates)
        return [{"voice": v, "coherence": c, "grounding": g, "base_v2": b,
                 "ranking_grade": ranking_grade(b, v, c, g)}
                for b, v, c, g in zip(baseline, voice, coherence, grounding, strict=True)]


def personalized_grade(entry, weights):
    features = [(entry[k] - 1.5) / 1.5 for k in ("base_v2", "voice", "coherence")]
    value = 3 * preferences.sigmoid(preferences.score(weights, features))
    status = entry["grounding"]["status"]
    if status == "contradicted":
        return min(value, .5)
    return min(3., value + (.2 if status == "supported" else 0.))


def grade_round(round_name, checkpoint, device, votes=None):
    directory = v2.st.round_dir(round_name)
    prompts = {p["id"]: p for p in v2.j.read_jsonl(directory / "prompts.jsonl")}
    candidates = v2.st.load_candidates(directory)
    judge = Judge(checkpoint, device)
    rows = [(pid, c["text"]) for pid, cs in candidates.items() for c in cs]
    values = judge.score([(prompts[pid], text) for pid, text in rows])
    grades = {pid: [] for pid in candidates}
    for (pid, _), entry in zip(rows, values, strict=True):
        grades[pid].append(entry)
    payload = {"judge": str(checkpoint), "grades": grades}
    output = directory / "judge_v3_grades.json"
    if votes is not None:
        snapshot = preferences.preference_snapshot(votes)
        payload["preferences"] = snapshot
        for pid, entries in grades.items():
            prompt = prompts[pid]
            message = prompt["context"][prompt["parent"]]["text"]
            weights = snapshot["weights"][preferences.question_kind(message)]
            for entry in entries:
                entry["original_ranking_grade"] = entry["ranking_grade"]
                entry["ranking_grade"] = personalized_grade(entry, weights)
        output = directory / "judge_v3_personalized_grades.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    print(json.dumps({"round": round_name, "candidates": len(rows), "path": str(output)}), flush=True)


def train(output, device, seed):
    torch.manual_seed(seed)
    backbone, tokenizer = runtime(device)
    train, selection = source_groups(tokenizer, seed)
    results = {}
    for axis in ("voice", "coherence"):
        a = make_pairs(train, axis, random.Random(seed + 1))
        b = make_pairs(selection, axis, random.Random(seed + 2))
        results[axis] = train_head(a, b, axis, backbone.lm, tokenizer, device)
    save_checkpoint(output, {"base_sha256": sha256_file(BASE), "seed": seed, "heads": results})
    print(json.dumps({"stage": "saved", "path": str(output)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=181126)
    parser.add_argument("--grade-round", help="Score this existing self-train round using the saved judge")
    parser.add_argument("--votes", type=Path, help="Personalize round grades using this A/B vote database")
    args = parser.parse_args()
    if args.votes and not args.grade_round:
        parser.error("--votes requires --grade-round")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.45, 0)
    device = torch.device(args.device)
    if args.grade_round:
        grade_round(args.grade_round, args.output, device, args.votes)
    else:
        train(args.output, device, args.seed)


if __name__ == "__main__":
    main()
