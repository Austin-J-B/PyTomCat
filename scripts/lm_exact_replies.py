"""Source-linked reply windows for the private, from-scratch CCC model.

The extra marker identifies an earlier message, never a future answer. Text is
unchanged. A fixed response reservation keeps evaluation prompts independent
of the length/content of the answer being scored.
"""
from __future__ import annotations

import collections
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

import lm_train as lm
from lm_tokenizer import Tokenizer

TARGET = "<reply_target>"
FORMAT_VERSION = 1


def extended_tokenizer(base):
    data = copy.deepcopy(base.data)
    if TARGET in base.id:
        raise ValueError("Expected the original tokenizer, without the reply marker")
    data["vocab"].append(TARGET)
    data["atomic"].append(TARGET)
    return Tokenizer(data)


def message_body(tokenizer, session, message):
    row = {**session, "msgs": [message], "cats": []}
    return lm.ids_for_session(tokenizer, row, False)[2:-1]


def clean_body(body, tokenizer):
    # Earlier reply-to-speaker metadata can refer to omitted messages. The
    # actual parent of the response gets its own unambiguous target marker.
    if len(body) > 2 and body[1] == tokenizer.id["<re>"]:
        return body[:1] + body[3:]
    return list(body)


def build_prefix(header, bodies, parent, opener, tokenizer, length, reserve,
                 marked=True, remove_parent_content=False):
    if not 0 <= parent < len(bodies) or not 1 <= reserve < length:
        raise ValueError("Invalid parent or response reservation")
    # Reserve the marker position even in its ablation, so removing it cannot
    # silently select a different set of surrounding messages.
    budget = length + 1 - reserve - len(header) - len(opener) - 1
    parent_body = clean_body(bodies[parent], tokenizer)
    if len(parent_body) > budget:
        return None
    selected = {parent}
    remaining = budget - len(parent_body)
    # The exact parent is mandatory, even outside the recent 64-message tail.
    # Optional messages remain in their original chronological order.
    for i in range(len(bodies) - 1, max(-1, len(bodies) - 65), -1):
        if i == parent:
            continue
        body = clean_body(bodies[i], tokenizer)
        if len(body) <= remaining:
            selected.add(i)
            remaining -= len(body)
    prefix = list(header)
    for i in sorted(selected):
        body = clean_body(bodies[i], tokenizer)
        if i == parent:
            if marked:
                prefix.append(tokenizer.id[TARGET])
            if remove_parent_content:
                body = [body[0], tokenizer.id["<eom>"]]
        prefix.extend(body)
    return prefix + list(opener)


@dataclass(frozen=True)
class ReplyReference:
    session: int
    parent: int
    reply: int
    session_id: str
    parent_id: str
    reply_id: str


class ExactReplies:
    """Validate references against source IDs; reuse the compact token cache."""

    def __init__(self, source, entries, pair_path, tokenizer, cache, length=512,
                 reserve=128, split="train"):
        self.tokenizer, self.cache = tokenizer, cache
        self.length, self.reserve = length, reserve
        self.references, self.excluded = [], collections.Counter()
        if not 1 <= reserve < length:
            raise ValueError("Response reservation must be smaller than context")
        grouped = collections.defaultdict(list)
        for record in lm.read_jsonl(pair_path):
            if record["split"] != split:
                raise ValueError("Reply index contains a different split")
            grouped[record["session_id"]].append(record)
        with Path(source).open("rb") as fh:
            for n, (_, offset) in enumerate(entries):
                fh.seek(offset)
                session = json.loads(fh.readline())
                if session["split"] != split or len(session["msgs"]) != cache.message_count(n):
                    raise ValueError("Source/index/cache session mismatch")
                for record in grouped.pop(session["id"], []):
                    p, r = record["target_index"], record["reply_index"]
                    if not 0 <= p < r < len(session["msgs"]):
                        raise ValueError("Reply parent must be an earlier source message")
                    parent, reply = session["msgs"][p], session["msgs"][r]
                    if (parent["source_id"] != record["target_source_id"]
                            or reply["source_id"] != record["reply_source_id"]
                            or reply.get("reply_to_id") != parent["source_id"]):
                        raise ValueError("Exact reply IDs disagree with the source")
                    if not reply["text"].strip() or lm.is_bot_command(reply["text"]):
                        self.excluded["empty_or_bot_command_reply"] += 1
                        continue
                    # A wrapped speaker slot/self-reply is ambiguous in the
                    # existing eight-slot format; do not teach that ambiguity.
                    if parent["s"] == reply["s"]:
                        self.excluded["same_speaker_slot"] += 1
                        continue
                    ref = ReplyReference(n, p, r, session["id"], parent["source_id"], reply["source_id"])
                    example = self.example(ref)
                    if example is None:
                        self.excluded["parent_or_response_exceeds_budget"] += 1
                    else:
                        self.references.append(ref)
        if grouped:
            raise ValueError("Reply index refers to sessions outside this source split")
        if not self.references:
            raise ValueError("No eligible exact replies")

    def header(self, session):
        c = self.cache
        return lm.ids_for_session(self.tokenizer, {"year": c.years[session],
            "channel": c.channels[session], "msgs": []}, True)[:-1]

    def body(self, session, message):
        return self.cache.body(session, message, message + 1)

    def example(self, ref, marked=True, remove_parent_content=False):
        tok = self.tokenizer
        reply_body = self.body(ref.session, ref.reply)
        start = 3 if reply_body[1:2] == [tok.id["<re>"]] else 1
        target = reply_body[start:]
        if len(target) > self.reserve:
            return None
        parent_body = self.body(ref.session, ref.parent)
        opener = [reply_body[0], tok.id["<re>"], parent_body[0]]
        # Read at most the recent tail plus the mandatory parent.
        first = max(0, ref.reply - 64)
        indices = sorted({ref.parent, *range(first, ref.reply)})
        bodies = [self.body(ref.session, i) for i in indices]
        prefix = build_prefix(self.header(ref.session), bodies, indices.index(ref.parent),
                              opener, tok, self.length, self.reserve, marked,
                              remove_parent_content)
        if prefix is None:
            return None
        return {"prefix": prefix, "target": target, "reference": ref}

    def sample(self, rng):
        return self.example(self.references[rng.randrange(len(self.references))])


def chat_prefix(tokenizer, session, speaker, length, reserve=128):
    """Use the same parent marker and context selection for a live user reply."""
    if not session["msgs"]:
        raise ValueError("An exact reply needs an earlier message")
    header = lm.ids_for_session(tokenizer, {**session, "msgs": []}, True)[:-1]
    bodies = [message_body(tokenizer, session, m) for m in session["msgs"]]
    opener = [tokenizer.id[f"<s{speaker}>"], tokenizer.id["<re>"], bodies[-1][0]]
    prefix = build_prefix(header, bodies, len(bodies) - 1, opener, tokenizer, length, reserve)
    if prefix is None:
        raise ValueError("The last message is too long for the exact-reply context budget")
    return [tokenizer.vocab[i] for i in prefix]


def stream_loss(logits, targets, groups, weights):
    """Fixed loss mass per stream, independent of window length or padding."""
    losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(),
                             ignore_index=-100, reduction="none").view_as(targets)
    total = logits.new_zeros((), dtype=torch.float32)
    details = {}
    for name, weight in weights.items():
        rows = torch.tensor([g == name for g in groups], device=targets.device)
        valid = targets.ne(-100) & rows[:, None]
        count = int(valid.sum().item())
        if weight and not count:
            raise ValueError(f"No supervised targets in active stream {name}")
        if count:
            mean = losses.masked_select(valid).mean()
            total = total + weight * mean
            details[name] = {"loss": float(mean.detach()), "targets": count, "weight": weight}
    return total, details


def fixed_panel(dataset, source, train_entries, count=64, seed=1771):
    """One event per channel-day; exclude exact normalized training answers.

    The pre-existing session split can share days with training. Record that
    limitation for every event instead of presenting it as a new blind split.
    """
    train_days, train_texts = set(), set()
    with Path(source).open("rb") as fh:
        for _, offset in train_entries:
            fh.seek(offset)
            row = json.loads(fh.readline())
            train_days.add((row["channel"], row["day"]))
            train_texts.update(" ".join(m["text"].casefold().split())
                               for m in row["msgs"] if m["text"])
    buckets = collections.defaultdict(list)
    for ref in dataset.references:
        ex = dataset.example(ref)
        # Remove attachment suffix and EOM for exact text overlap filtering.
        ids = ex["target"]
        stop = next((i for i, t in enumerate(ids) if t in {
            dataset.tokenizer.id["<photo>"], dataset.tokenizer.id["<img>"],
            dataset.tokenizer.id["<eom>"]}), len(ids))
        text = dataset.tokenizer.decode(ids[:stop])
        if " ".join(text.casefold().split()) in train_texts:
            continue
        buckets[dataset.cache.channels[ref.session]].append(ref)
    rng = random.Random(seed)
    for refs in buckets.values():
        rng.shuffle(refs)
    panel, days = [], set()
    while len(panel) < count and any(buckets.values()):
        for channel in sorted(buckets):
            refs = buckets[channel]
            while refs:
                ref = refs.pop()
                day = dataset.cache.days[ref.session]
                key = (channel, day)
                if key in days:
                    continue
                days.add(key)
                panel.append({**ref.__dict__, "channel": channel, "day": day,
                              "separate_train_day": key not in train_days})
                break
            if len(panel) >= count:
                break
    return panel


def prepare_data(source, pairs, base_path, work, length=512, reserve=128,
                 panel_size=64, panel_seed=1771):
    """Build private caches and freeze a reproducible development panel."""
    source, pairs, base_path, work = map(Path, (source, pairs, base_path, work))
    private = lm.PRIVATE.resolve()
    if any(not p.resolve().is_relative_to(private) for p in (source, pairs, base_path, work)):
        raise ValueError("Reply data and derived artifacts must stay in cache/tomcat_lm")
    source_hash = lm.sha256_file(source)
    manifest = json.loads((pairs / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_sha256"] != source_hash:
        raise ValueError("Reply index was built from a different source corpus")
    base = Tokenizer.load(base_path)
    tokenizer = extended_tokenizer(base)
    work.mkdir(parents=True, exist_ok=True)
    tokenizer_path = work / "tokenizer.json"
    if tokenizer_path.exists():
        if Tokenizer.load(tokenizer_path).data != tokenizer.data:
            raise ValueError("Derived tokenizer changed; use a new artifacts directory")
    else:
        tokenizer.save(tokenizer_path)
    index, val_days = lm.index_sessions(source)
    cache_key = "|".join((source_hash, lm.sha256_file(tokenizer_path),
                          lm.sha256_file(Path(lm.__file__).with_name("lm_tokenizer.py"))))
    datasets, caches = {}, {}
    for split in ("train", "val"):
        path = work / f"{split}_tokens.npz"
        key = cache_key + "|" + split
        cache = lm.TokenCache.load(path, key)
        if cache is None:
            print(json.dumps({"stage": "tokenizing_exact_replies", "split": split}), flush=True)
            cache = lm.TokenCache.build(source, [offset for _, offset in index[split]], tokenizer)
            cache.save(path, key)
        caches[split] = cache
        datasets[split] = ExactReplies(source, index[split], pairs / f"{split}.jsonl",
            tokenizer, cache, length, reserve, split)
    settings = {"source_sha256": source_hash, "val_pairs_sha256": lm.sha256_file(pairs / "val.jsonl"),
                "tokenizer_sha256": lm.sha256_file(tokenizer_path), "context": length,
                "response_reserve": reserve, "panel_size": panel_size, "seed": panel_seed,
                "format_version": FORMAT_VERSION,
                "builder_sha256": lm.sha256_file(Path(__file__))}
    panel_path = work / f"panel_ctx{length}_reserve{reserve}_n{panel_size}_seed{panel_seed}.json"
    if panel_path.exists():
        frozen = json.loads(panel_path.read_text(encoding="utf-8"))
        if frozen["settings"] != settings:
            raise ValueError("Frozen development panel settings changed; use a new artifacts directory")
        panel = frozen["events"]
    else:
        panel = fixed_panel(datasets["val"], source, index["train"], panel_size, panel_seed)
        if not panel:
            raise ValueError("No eligible held-out replies after duplicate filtering")
        panel_path.write_text(json.dumps({"settings": settings, "events": panel}, indent=2) + "\n",
                              encoding="utf-8")
    return {"tokenizer": tokenizer, "tokenizer_path": tokenizer_path, "index": index,
            "validation_days": val_days, "datasets": datasets, "caches": caches,
            "panel": panel, "panel_path": panel_path}


@torch.inference_mode()
def score_panel(model, dataset, panel, device):
    """Paired reply prediction diagnostics; these do not measure human coherence."""
    model.eval()
    events = []
    for record in panel:
        ref = ReplyReference(**{k: record[k] for k in ReplyReference.__dataclass_fields__})
        event = {"reply_id": ref.reply_id, "separate_train_day": record["separate_train_day"]}
        for name, options in (("marked", {}), ("unmarked", {"marked": False}),
                              ("parent_content_removed", {"remove_parent_content": True})):
            ex = dataset.example(ref, **options)
            prefix, target = ex["prefix"], ex["target"]
            x = torch.tensor([prefix + target[:-1]], dtype=torch.long, device=device)
            logits = model(x)[0, len(prefix) - 1:].float()
            loss = F.cross_entropy(logits, torch.tensor(target, device=device), reduction="sum")
            event[name] = float(loss)
            event["targets"] = len(target)
        events.append(event)

    def summary(rows):
        tokens = sum(r["targets"] for r in rows)
        if not tokens:
            return {"events": 0, "target_tokens": 0}
        scores = {name: sum(r[name] for r in rows) / tokens
                  for name in ("marked", "unmarked", "parent_content_removed")}
        return {"events": len(rows), "target_tokens": tokens, "nats_per_target_token": scores,
                "parent_content_gain_nats_per_token": scores["parent_content_removed"] - scores["marked"],
                "marker_gain_nats_per_token": scores["unmarked"] - scores["marked"]}

    return {"overall": summary(events),
            "separate_train_day_subset": summary([r for r in events if r["separate_train_day"]]),
            "events": events,
            "limitations": ["Development diagnostics on the existing validation split, not a blind test.",
                "Many validation channel-days also contain training sessions; the separate-day subset is small.",
                "Targets include response text, attachment labels and end marker; lower loss does not establish coherence.",
                "Removing parent content changes length and may leave useful information in other retained messages.",
                "Source members can joke or be mistaken; a linked response is not a factual gold answer."]}
