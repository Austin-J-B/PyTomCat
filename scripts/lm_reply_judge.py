"""Our own reply judge: a small grading head on the TomCat backbone, trained on the LLM judges' grades.

Local research only; nothing leaves the laptop once trained. Data in cache/tomcat_lm/reply_judge/.

The judge reads the real conversation, the reply opener and one reply, and predicts a grade
distribution over 0-3 (the rubric in lm_judge_auto). Features: the last layer's state at the
reply's <eom> plus the mean over the reply's tokens. Targets: the three LLM passes' grades as
a soft distribution. The backbone's bottom layers stay frozen.

Training data: every graded reply (and hidden real reply) of the self-train rounds, except
prompts held out in judge_gold/heldout_prompts.json. Probed often (--eval-every) on:
  llm-val    held-back training-round prompts: correlation with the LLM judges' mean grade
  gold       blind Claude grades (judge_gold): correlation, exact / within-1 agreement
  probes     nuance probes vs their original reply: how often the judge ranks the damaged
             reply lower (swapped / paren / stutter / truncated), and by how much
  real       mean score of real member replies vs model replies

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_reply_judge.py train
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_reply_judge.py probe --judge cache/tomcat_lm/reply_judge/judge.pt
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_selftrain as st
from lm_train import save_checkpoint, sha256_file

OUT = j.PRIVATE / "reply_judge"
GOLD = j.PRIVATE / "judge_gold"
ROUNDS = ("round1", "round1b")


def reply_tokens(tokenizer, item: dict, text: str) -> list[str]:
    """Tokens of `text` as this item's reply message, through <eom> (as the model would write it)."""
    msg = {"s": item["speaker"], "text": text, **({"re": item["re"]} if item.get("re") else {})}
    tokens = tokenizer.session_tokens({"year": item["year"], "channel": item["channel"], "msgs": [msg]}, tags=True)
    if item.get("re"):
        return tokens[tokens.index("<re>") + 2:-1]
    return tokens[tokens.index(f"<s{item['speaker']}>") + 1:-1]


def encode(tokenizer, item: dict, reply: list[str], limit: int):
    """(ids, reply start, reply end) for conversation + opener + reply; drops the oldest messages to fit."""
    opener = st.opener_tokens(item)
    reply = reply[: limit // 2 - 1] + ["<eom>"] if len(reply) > limit // 2 else reply
    msgs = list(item["context"])
    while True:
        head = tokenizer.session_tokens({"year": item["year"], "channel": item["channel"], "msgs": msgs}, tags=True)[:-1]
        tokens = head + opener + reply
        if len(tokens) <= limit or len(msgs) <= 1:
            break
        msgs = msgs[1:]
    tokens = tokens[-limit:]
    ids = [tokenizer.id[t] for t in tokens]
    return ids, len(tokens) - len(reply), len(tokens) - 1


N_FEAT = 5  # context-fit features from the frozen base model (fit_features)


def hidden_states(lm, ids):
    if hasattr(lm, "walk") and any(getattr(lm.cfg, k, False) for k in (
            "logit_softcap", "value_residual", "unet_skips", "head_gate", "single_scale_norm", "embed_proj")):
        x, factors, _ = lm.prepare(ids)  # 2026-11-26 architecture: the model's own block loop
        return lm.norm(lm.run_blocks(x, factors))
    x = lm.token(ids)
    if lm.position is not None:
        x = x + lm.position(torch.arange(ids.shape[1], device=ids.device))[None]
    factors = ((lm.rope_cosine[:ids.shape[1]], lm.rope_sine[:ids.shape[1]])
               if lm.cfg.variant == "modern" else None)
    for block in lm.blocks:
        x = block(x, factors)
    return lm.norm(x)


class ReplyJudge(torch.nn.Module):
    def __init__(self, lm, hidden: int = 256, classes: int = 4, feats: bool = False):
        super().__init__()
        self.lm, width = lm, lm.cfg.width
        self.n_feat = N_FEAT if feats else 0
        self.ref = None  # frozen base model for the features (not saved; rebuilt from the checkpoint)
        self.head = torch.nn.Sequential(torch.nn.Linear(2 * width + self.n_feat, hidden), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                        torch.nn.Linear(hidden, classes))

    def forward(self, ids, start, end, feat=None):
        pooled = reply_representation(self.lm, ids, start, end)
        if self.n_feat:
            pooled = torch.cat((pooled, feat.to(pooled.dtype)), -1)
        return self.head(pooled.float())


def reply_representation(lm, ids, start, end):
    h = hidden_states(lm, ids)
    rows = torch.arange(ids.shape[0], device=ids.device)
    pos = torch.arange(ids.shape[1], device=ids.device)[None]
    mask = ((pos >= start[:, None]) & (pos <= end[:, None])).to(h.dtype)[..., None]
    mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
    return torch.cat((h[rows, end], mean), -1)


@torch.inference_mode()
def fit_features(ref, tokenizer, examples, device, limit, size=16, progress=None):
    """Per reply, from the frozen base model: how well the reply fits THIS conversation.

    [mean log p(reply | conversation), mean log p(reply | no conversation), their difference
    (per-token PMI: drops when the reply is moved to another conversation), log p(<eom> | reply)
    (low when the reply is cut off), log of the reply length]. Adds e["feat"] in place.
    """
    pad = tokenizer.id["<pad>"]
    ref.eval()

    def logps(rows, mode):
        out = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda k: len(rows[k][0]))
        started = time.perf_counter()
        for b in range(0, len(order), size):
            g = order[b:b + size]
            w = max(len(rows[k][0]) for k in g)
            ids = torch.full((len(g), w), pad, dtype=torch.long)
            for i, k in enumerate(g):
                ids[i, :len(rows[k][0])] = torch.tensor(rows[k][0])
            ids = ids.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                states = hidden_states(ref, ids[:, :-1])
                # Only reply positions need vocabulary logits. Projecting every context
                # position caused the large allocations in the failed feature passes.
                reply_states = torch.cat([states[i, rows[k][1] - 1:rows[k][2]] for i, k in enumerate(g)])
                targets = torch.cat([ids[i, rows[k][1]:rows[k][2] + 1] for i, k in enumerate(g)])
                output = ref.output.weight if hasattr(ref, "output") else ref.token.weight
                logits = F.linear(reply_states, output, ref.bias)
                lp = -F.cross_entropy(logits.float(), targets, reduction="none")
            lp = lp.cpu()
            cursor = 0
            for i, k in enumerate(g):
                _, s, e = rows[k]
                n = e - s + 1
                t = lp[cursor:cursor + n]
                out[k] = (t.sum().item(), t.numel(), t[-1].item())
                cursor += n
            del states, reply_states, targets, logits, ids, lp
            done = min(b + size, len(order))
            if progress and (done % 4096 == 0 or done == len(order)):
                print(json.dumps({"stage": "features", "dataset": progress, "mode": mode,
                                  "done": done, "total": len(order),
                                  "seconds": round(time.perf_counter() - started, 1)}), flush=True)
        return out

    todo = [e for e in examples if "feat" not in e]
    if not todo:
        return
    ctx = logps([(e["ids"], e["start"], e["end"]) for e in todo], "with_context")
    bare = []
    for e in todo:
        item = {**e["item"], "context": [{"s": e["item"]["re"], "text": ""}]}
        bare.append(encode(tokenizer, item, e["reply"], limit))
    noctx = logps(bare, "without_context")
    for e, (lp, n, eom), (lp0, _, _) in zip(todo, ctx, noctx):
        e["feat"] = [lp / n, lp0 / n, (lp - lp0) / n, eom, math.log(n)]
    if device.type == "cuda":
        torch.cuda.empty_cache()


def prepare_features(ref, tokenizer, examples, device, limit, size, path, reference_hash):
    fingerprint = hashlib.sha256(("reply-features-v1:" + reference_hash).encode())
    fingerprint.update(json.dumps(tokenizer.vocab, ensure_ascii=True).encode())
    for example in examples:
        item = example["item"]
        value = [example["ids"], example["start"], example["end"], example["reply"],
                 item["year"], item["channel"], item["speaker"], item["re"]]
        fingerprint.update(json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode())
    key = fingerprint.hexdigest()
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved.get("key") == key and len(saved["features"]) == len(examples):
            for example, feature in zip(examples, saved["features"].tolist()):
                example["feat"] = feature
            print(f"Loaded cached features for {path.stem}", flush=True)
            return
    fit_features(ref, tokenizer, examples, device, limit, size=size, progress=path.stem)
    save_checkpoint(path, {"key": key, "features": torch.tensor([e["feat"] for e in examples])})


def score(logits) -> torch.Tensor:
    return (logits.softmax(-1) * torch.arange(logits.shape[-1], device=logits.device)).sum(-1)


def batches(examples, size, device, pad, shuffle_rng=None):
    order = list(range(len(examples)))
    if shuffle_rng is not None:
        shuffle_rng.shuffle(order)
        # similar lengths together: less padding, much faster on the GPU
        chunks = [order[i:i + size * 50] for i in range(0, len(order), size * 50)]
        order = [k for chunk in chunks for k in sorted(chunk, key=lambda k: len(examples[k]["ids"]))]
        groups = [order[i:i + size] for i in range(0, len(order), size)]
        shuffle_rng.shuffle(groups)
    else:
        groups = [order[i:i + size] for i in range(0, len(order), size)]
    for g in groups:
        rows = [examples[k] for k in g]
        width = max(len(r["ids"]) for r in rows)
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r["ids"])] = torch.tensor(r["ids"])
        start = torch.tensor([r["start"] for r in rows])
        end = torch.tensor([r["end"] for r in rows])
        feat = torch.tensor([r["feat"] for r in rows]).to(device) if "feat" in rows[0] else None
        yield g, ids.to(device, non_blocking=True), start.to(device), end.to(device), feat


def load_examples(tokenizer, limit: int, val_share: float = 0.1, heldout_only: bool = False, rounds=ROUNDS):
    """(train, llm-val) examples from the graded self-train rounds, minus the gold set's prompts.

    heldout_only: instead, every graded reply of the gold set's held-out prompts (never
    trained on) as one list: the test of agreement with the LLM judges' keep/reject decisions.
    rounds: which graded rounds (default the original two, so llm-val stays the same set across judges).
    """
    heldout = set(json.loads((GOLD / "heldout_prompts.json").read_text(encoding="utf-8")))
    examples = []
    for name in rounds:
        out = st.round_dir(name)
        path = out / "grades.json"
        if not path.exists():
            continue
        grades = json.loads(path.read_text(encoding="utf-8"))
        prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
        cands = st.load_candidates(out)
        for pid, g in grades.items():
            if (pid in heldout) != heldout_only or pid not in cands or not all(p in g for p in st.PASSES):
                continue
            if len(g[next(iter(st.PASSES))]["candidates"]) != len(cands[pid]):
                continue
            item = prompts[pid]
            options = [(c["tokens"], [g[p]["candidates"][k] for p in st.PASSES], "model")
                       for k, c in enumerate(cands[pid])]
            options.append((reply_tokens(tokenizer, item, item["real"]), [g[p]["real"] for p in st.PASSES], "real"))
            for tokens, votes, source in options:
                ids, start, end = encode(tokenizer, item, tokens, limit)
                target = [0.0] * 4
                for v in votes:
                    target[int(round(v))] += 1 / len(votes)
                examples.append({"prompt": pid, "ids": ids, "start": start, "end": end, "target": target,
                                 "mean": sum(votes) / len(votes), "source": source, "votes": votes,
                                 "decision": decision(votes), "item": item, "reply": tokens})
    if heldout_only:
        return examples
    prompts = sorted({e["prompt"] for e in examples})
    random.Random(0).shuffle(prompts)
    val = set(prompts[: max(1, int(len(prompts) * val_share))])
    return [e for e in examples if e["prompt"] not in val], [e for e in examples if e["prompt"] in val]


def decision(votes) -> str:
    """The self-train rule (lm_selftrain.report): keep, reject, or in between."""
    if sum(votes) >= st.KEEP_SUM * len(votes) / 3 and min(votes) >= 2:
        return "keep"
    return "reject" if max(votes) <= st.REJECT_MAX else "middle"


def auc(pos, neg) -> float:
    """Chance a random positive scores above a random negative (ties count half)."""
    ranked = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        k = i
        while k < len(ranked) and ranked[k][0] == ranked[i][0]:
            k += 1
        rank_sum += sum(1 for x in ranked[i:k] if x[1]) * (i + k + 1) / 2
        i = k
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)) if pos and neg else float("nan")


def thresholds(scores, examples) -> tuple[float, float]:
    """Judge-score cutoffs that keep / reject the same share of model replies as the LLM rule did."""
    model = sorted((s, e["decision"]) for s, e in zip(scores, examples) if e["source"] == "model")
    keep_share = sum(d == "keep" for _, d in model) / len(model)
    reject_share = sum(d == "reject" for _, d in model) / len(model)
    values = [s for s, _ in model]
    return values[int(len(values) * (1 - keep_share))], values[max(0, int(len(values) * reject_share) - 1)]


def decision_report(scores, examples, cut) -> dict:
    """Agreement with the LLM judges' keep/reject decisions, at the given cutoffs."""
    model = [(s, e) for s, e in zip(scores, examples) if e["source"] == "model"]
    keep_cut, reject_cut = cut
    mine = ["keep" if s >= keep_cut else "reject" if s <= reject_cut else "middle" for s, _ in model]
    theirs = [e["decision"] for _, e in model]
    kept = [t for m, t in zip(mine, theirs) if m == "keep"]
    rejected = [t for m, t in zip(mine, theirs) if m == "reject"]
    return {
        "replies": len(model),
        "keep_auc": auc([s for s, e in model if e["decision"] == "keep"], [s for s, e in model if e["decision"] != "keep"]),
        "judge_keep_share": len(kept) / len(model),
        "of_judge_kept_llm_keep": sum(t == "keep" for t in kept) / max(1, len(kept)),
        "of_judge_kept_llm_reject": sum(t == "reject" for t in kept) / max(1, len(kept)),
        "of_llm_keep_judge_kept": sum(m == "keep" and t == "keep" for m, t in zip(mine, theirs)) / max(1, theirs.count("keep")),
        "of_judge_rejected_llm_reject": sum(t == "reject" for t in rejected) / max(1, len(rejected)),
        "of_judge_rejected_llm_keep": sum(t == "keep" for t in rejected) / max(1, len(rejected)),
        "r_with_llm_mean": pearson([s for s, _ in model], [e["mean"] for _, e in model]),
    }


def contrast_pairs(good, tokenizer, limit, rng, count):
    """Pairs (better, worse) built from training conversations only, no new labels needed:
    swap       a good reply in its own conversation vs the same reply in another conversation
    truncate   a good reply vs a copy cut off partway (replies of 8+ tokens)
    The gold set's paren/stutter probes are left out on purpose, so they stay clean tests.
    """
    pairs = []
    for _ in range(count):
        e = rng.choice(good)
        if rng.random() < 0.5:
            other = rng.choice(good)
            while other["prompt"] == e["prompt"]:
                other = rng.choice(good)
            ids, start, end = encode(tokenizer, other["item"], e["reply"], limit)
            where, reply = other["item"], e["reply"]
        else:
            body = e["reply"][:-1]
            if len(body) < 8:
                continue
            cut = body[: max(2, int(len(body) * rng.uniform(0.3, 0.6)))] + ["<eom>"]
            ids, start, end = encode(tokenizer, e["item"], cut, limit)
            where, reply = e["item"], cut
        pairs.append((e, {"ids": ids, "start": start, "end": end, "item": where, "reply": reply}))
    return pairs


def load_gold(tokenizer, limit: int) -> list[dict]:
    """Gold items with Claude grades (judge_gold/gold.json); probes keep their original for pairing."""
    path = GOLD / "gold.json"
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    prompts = {}
    for name in ROUNDS:
        prompts.update({p["id"]: p for p in j.read_jsonl(st.round_dir(name) / "prompts.jsonl")})
    out = []
    for r in rows:
        item = prompts[r["id"]]
        ids, start, end = encode(tokenizer, item, reply_tokens(tokenizer, item, r["text"]), limit)
        out.append({**r, "ids": ids, "start": start, "end": end, "item": item,
                    "reply": reply_tokens(tokenizer, item, r["text"])})
    return out


@torch.inference_mode()
def predict(judge, examples, device, pad, size=64) -> list[float]:
    judge.eval()
    out = [0.0] * len(examples)
    if judge.n_feat:
        fit_features(judge.ref, judge.tokenizer, examples, device, judge.lm.cfg.max_length)
    for g, ids, start, end, feat in batches(examples, size, device, pad):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            s = score(judge(ids, start, end, feat)).tolist()
        for k, v in zip(g, s):
            out[k] = v
    return out


def pearson(a, b) -> float:
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return cov / math.sqrt(va * vb) if va and vb else float("nan")


def extra_report(judge, val, device, pad) -> dict:
    """On the extra rounds' held-back prompts: correlation with the LLM mean, overall and among model replies
    of 6+ tokens (the judge learned "long = bad" from old models' replies), and mean score by length."""
    s = predict(judge, val, device, pad)
    model = [(x, e) for x, e in zip(s, val) if e["source"] == "model"]
    long = [(x, e) for x, e in model if len(e["reply"]) > 6]
    short = [(x, e) for x, e in model if len(e["reply"]) <= 3]
    mean = lambda v: sum(v) / max(1, len(v))
    return {"extra_val_r": pearson(s, [e["mean"] for e in val]),
            "extra_long_r": pearson([x for x, _ in long], [e["mean"] for _, e in long]),
            "extra_short_judge": mean([x for x, _ in short]), "extra_short_llm": mean([e["mean"] for _, e in short]),
            "extra_long_judge": mean([x for x, _ in long]), "extra_long_llm": mean([e["mean"] for _, e in long])}


def probe_report(judge, val, gold, device, pad, verbose=True, heldout=None) -> dict:
    """The checks AJ asked for, as one dict (printed when verbose)."""
    res = {}
    if val:
        s = predict(judge, val, device, pad)
        res["llm_val_r"] = pearson(s, [e["mean"] for e in val])
        real = [x for x, e in zip(s, val) if e["source"] == "real"]
        model = [x for x, e in zip(s, val) if e["source"] == "model"]
        res["real_mean"], res["model_mean"] = sum(real) / len(real), sum(model) / len(model)
        res["cut"] = thresholds(s, val)
        if heldout:
            hs = predict(judge, heldout, device, pad)
            res["decisions"] = decision_report(hs, heldout, res["cut"])
    if gold:
        s = predict(judge, gold, device, pad)
        for e, x in zip(gold, s):
            e["judge"] = x
        graded = [e for e in gold if e.get("claude")]
        claude = [sum(e["claude"]) / len(e["claude"]) for e in graded]
        mine = [e["judge"] for e in graded]
        res["gold_r"] = pearson(mine, claude)
        res["gold_exact"] = sum(round(m) == round(c) for m, c in zip(mine, claude)) / len(graded)
        res["gold_within1"] = sum(abs(m - c) <= 1 for m, c in zip(mine, claude)) / len(graded)
        llm = [(e["judge"], sum(e["llm"]) / 3, sum(e["claude"]) / len(e["claude"])) for e in graded if e.get("llm")]
        res["llm_vs_claude_r"] = pearson([x[1] for x in llm], [x[2] for x in llm])  # the ceiling to beat
        res["judge_vs_claude_same_items_r"] = pearson([x[0] for x in llm], [x[2] for x in llm])
        base = {(e["id"], e["text"]): e for e in gold if e["group"] == "probe_original"}
        for kind in ("swapped", "paren", "stutter", "truncated"):
            pairs = [(base[(e["id"], e["base"])], e) for e in gold
                     if e["group"] == f"probe_{kind}" and (e["id"], e["base"]) in base]
            if not pairs:
                continue
            res[f"probe_{kind}_lower"] = sum(p["judge"] > q["judge"] for p, q in pairs) / len(pairs)
            res[f"probe_{kind}_drop"] = sum(p["judge"] - q["judge"] for p, q in pairs) / len(pairs)
            withc = [(p, q) for p, q in pairs if p.get("claude") and q.get("claude")]
            if withc:
                res[f"probe_{kind}_claude_drop"] = sum(sum(p["claude"]) / len(p["claude"]) - sum(q["claude"]) / len(q["claude"])
                                                       for p, q in withc) / len(withc)
        groups = collections.defaultdict(list)
        for e in graded:
            groups[e["group"]].append((e["judge"], sum(e["claude"]) / len(e["claude"])))
        res["groups"] = {g: [round(sum(a for a, _ in v) / len(v), 2), round(sum(b for _, b in v) / len(v), 2), len(v)]
                         for g, v in sorted(groups.items())}
    if verbose:
        rnd = lambda v: round(v, 3) if isinstance(v, float) else [rnd(x) for x in v] if isinstance(v, (list, tuple)) else v
        flat = {k: rnd(v) for k, v in res.items() if k not in ("groups", "decisions")}
        print("  " + json.dumps(flat), flush=True)
        if "decisions" in res:
            print("  round-1 decisions on held-out prompts: " + json.dumps({k: rnd(v) for k, v in res["decisions"].items()}),
                  flush=True)
        if "groups" in res:
            print("  judge / Claude mean by group: " + ", ".join(f"{g} {a}/{b} (n={n})" for g, (a, b, n) in res["groups"].items()),
                  flush=True)
    return res


def build_judge(checkpoint: Path, tokenizer, device, train_layers: int, hidden: int, feats: bool = False,
                classes: int = 4):
    import lm_sample
    lm, _ = lm_sample.load_model(checkpoint, tokenizer, device)
    judge = ReplyJudge(lm, hidden, classes=classes, feats=feats).to(device)
    judge.tokenizer = tokenizer
    if feats:
        ref, _ = lm_sample.load_model(checkpoint, tokenizer, device)
        judge.ref = ref.eval().requires_grad_(False)
    keep = {f"blocks.{i}." for i in range(len(lm.blocks) - train_layers, len(lm.blocks))}
    for name, p in lm.named_parameters():
        p.requires_grad_(any(name.startswith(k) for k in keep) or name.startswith("norm."))
    return judge


def train(args) -> None:
    from lm_tokenizer import Tokenizer
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    if device.type == "cuda":
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device_index)
        print(json.dumps({"stage": "memory_limit", "fraction": args.cuda_memory_fraction,
                          "limit_mib": round(torch.cuda.get_device_properties(device).total_memory
                                             * args.cuda_memory_fraction / 1024 ** 2)}), flush=True)
    judge = build_judge(Path(args.checkpoint), tokenizer, device, args.train_layers, args.hidden, args.feats)
    pad = tokenizer.id["<pad>"]
    limit = judge.lm.cfg.max_length
    train_ex, val_ex = load_examples(tokenizer, limit, args.val_share)
    extra_val = []
    if args.extra_rounds:  # e.g. BigKahuna-era graded replies; their own val split is reported as extra_val_r
        extra_train, extra_val = load_examples(tokenizer, limit, args.val_share, rounds=args.extra_rounds)
        train_ex += extra_train
        print(f"extra rounds {args.extra_rounds}: train {len(extra_train)}, val {len(extra_val)}", flush=True)
    heldout = load_examples(tokenizer, limit, heldout_only=True)
    gold = load_gold(tokenizer, limit)
    print(f"train {len(train_ex)} replies, llm-val {len(val_ex)}, held-out decisions {len(heldout)}, gold {len(gold)}; "
          f"trainable {sum(p.numel() for p in judge.parameters() if p.requires_grad):,}", flush=True)
    body = [p for n, p in judge.named_parameters() if p.requires_grad and not n.startswith("head.")]
    optimizer = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": judge.head.parameters(), "lr": args.head_lr}],
                                  weight_decay=0.01, fused=device.type == "cuda")
    total = args.epochs * math.ceil(len(train_ex) / args.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=[args.lr, args.head_lr], total_steps=total,
                                                pct_start=0.05)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{args.name}.pt"
    if args.feats:
        reference_hash = sha256_file(Path(args.checkpoint))
        for name, part in (("train", train_ex), ("validation", val_ex), ("heldout", heldout), ("gold", gold),
                           ("extra_validation", extra_val)):
            if not part:
                continue
            prepare_features(judge.ref, tokenizer, part, device, limit, args.feature_batch_size,
                             OUT / f"{args.name}_features_{name}.pt", reference_hash)
        print("context-fit features ready", flush=True)
    by_prompt = collections.defaultdict(list)
    for e in train_ex:
        by_prompt[e["prompt"]].append(e)
    rank_prompts = [v for v in by_prompt.values() if max(x["mean"] for x in v) - min(x["mean"] for x in v) >= 1]
    good = [e for e in train_ex if e["mean"] >= 2.5]  # replies the LLM judges rated good: contrast anchors
    step, best, started, history = 0, None, time.perf_counter(), []
    print("step 0 (untrained head):", flush=True)
    probe_report(judge, val_ex, gold, device, pad, heldout=heldout)
    for epoch in range(args.epochs):
        for g, ids, start, end, feat in batches(train_ex, args.batch_size, device, pad, rng):
            judge.train()
            target = torch.tensor([train_ex[k]["target"] for k in g], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = judge(ids, start, end, feat)
            loss = -(target * logits.float().log_softmax(-1)).sum(-1).mean()
            if args.rank:  # same-conversation pairs: the higher LLM grade should score higher
                hi, lo = [], []
                for v in rng.sample(rank_prompts, min(args.rank_batch, len(rank_prompts))):
                    a, b = rng.sample(v, 2)
                    while abs(a["mean"] - b["mean"]) < 1:
                        a, b = rng.sample(v, 2)
                    hi.append(a if a["mean"] > b["mean"] else b)
                    lo.append(b if a["mean"] > b["mean"] else a)
                _, rids, rstart, rend, rfeat = next(batches(hi + lo, len(hi) * 2, device, pad))
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    s = score(judge(rids, rstart, rend, rfeat))
                n = len(hi)
                loss = loss + args.rank * -F.logsigmoid(2.0 * (s[:n] - s[n:])).mean()
            if args.contrast:
                pairs = contrast_pairs(good, tokenizer, limit, rng, args.contrast_batch)
                rows = [p for p, _ in pairs] + [q for _, q in pairs]
                if args.feats:
                    fit_features(judge.ref, tokenizer, [q for _, q in pairs], device, limit)
                _, cids, cstart, cend, cfeat = next(batches(rows, len(rows), device, pad))
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    s = score(judge(cids, cstart, cend, cfeat))
                n = len(pairs)
                loss = loss + args.contrast * -F.logsigmoid(2.0 * (s[:n] - s[n:])).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0)
            optimizer.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                print(json.dumps({"stage": "training", "step": step, "total": total,
                                  "epoch": epoch + 1, "loss": round(loss.item(), 5),
                                  "seconds": round(time.perf_counter() - started, 1)}), flush=True)
            if step % args.eval_every == 0 or step == total:
                rate = step * args.batch_size / (time.perf_counter() - started)
                print(f"step {step}/{total} (epoch {epoch + 1}) loss {loss.item():.4f}, {rate:.0f} replies/s", flush=True)
                res = probe_report(judge, val_ex, gold, device, pad, heldout=heldout)
                if extra_val:
                    res.update(extra_report(judge, extra_val, device, pad))
                    print("  extra:", json.dumps({k: res[k] for k in res if k.startswith("extra_")}), flush=True)
                history.append({"step": step, **{k: v for k, v in res.items() if k != "groups"}})
                key = res["llm_val_r"]
                if best is None or key > best:
                    best = key
                    save_checkpoint(out_path, {"head": judge.head.state_dict(), "lm": judge.lm.state_dict(),
                                               "checkpoint": args.checkpoint, "hidden": args.hidden,
                                               "feats": args.feats, "step": step, "metrics": res})
    (OUT / f"{args.name}_history.json").write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
    print(f"best {best:.3f}; saved {out_path}")


def load_judge(path: Path, tokenizer, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    judge = build_judge(Path(saved["checkpoint"]), tokenizer, device, 0, saved["hidden"], saved.get("feats", False),
                        saved.get("classes", 4))  # 5 for rubric-v2 judges (lm_rank_judge.py, grades 0-4)
    judge.lm.load_state_dict(saved["lm"])
    judge.head.load_state_dict(saved["head"])
    return judge.eval()


def probe(args) -> None:
    from lm_tokenizer import Tokenizer
    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    judge = load_judge(Path(args.judge), tokenizer, device)
    limit = judge.lm.cfg.max_length
    _, val_ex = load_examples(tokenizer, limit)
    gold = load_gold(tokenizer, limit)
    probe_report(judge, val_ex, gold, device, tokenizer.id["<pad>"])
    worst = sorted((e for e in gold if e.get("claude")), key=lambda e: -abs(e["judge"] - sum(e["claude"]) / len(e["claude"])))
    print("\nLargest judge vs Claude gaps:")
    for e in worst[: args.show]:
        print(f"  [{e['group']}] judge {e['judge']:.2f} claude {e['claude']}  {j.one_line(e['text'])[:100]}")


def grade(args) -> None:
    """Score every candidate (and the real reply) of a self-train round with our judge: judge_grades.json."""
    from lm_tokenizer import Tokenizer
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    saved = torch.load(args.judge, map_location="cpu", weights_only=False)
    judge = load_judge(Path(args.judge), tokenizer, device)
    limit, pad = judge.lm.cfg.max_length, tokenizer.id["<pad>"]
    out = st.round_dir(args.round)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    cands = st.load_candidates(out)
    rows = []
    for pid, cs in cands.items():
        item = prompts[pid]
        for k, c in enumerate(cs):
            rows.append((pid, k, encode(tokenizer, item, c["tokens"], limit), item, c["tokens"]))
        real = reply_tokens(tokenizer, item, item["real"])
        rows.append((pid, -1, encode(tokenizer, item, real, limit), item, real))
    rows.sort(key=lambda r: len(r[2][0]))  # length-sorted batches: little padding
    examples = [{"ids": ids, "start": s, "end": e, "item": it, "reply": rep}
                for _, _, (ids, s, e), it, rep in rows]
    started = time.perf_counter()
    scores = predict(judge, examples, device, pad, size=args.batch_size)
    result = {pid: {"candidates": [None] * len(cs), "real": None} for pid, cs in cands.items()}
    for (pid, k, *_), x in zip(rows, scores):
        if k < 0:
            result[pid]["real"] = round(x, 4)
        else:
            result[pid]["candidates"][k] = round(x, 4)
    keep_cut, reject_cut = saved["metrics"]["cut"]
    payload = {"judge": str(args.judge), "step": saved["step"], "cut": [keep_cut, reject_cut], "grades": result}
    (out / "judge_grades.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    model = [x for (_, k, *_), x in zip(rows, scores) if k >= 0]
    real = [x for (_, k, *_), x in zip(rows, scores) if k < 0]
    print(json.dumps({"replies": len(model), "prompts": len(result), "seconds": round(time.perf_counter() - started, 1),
                      "model_mean": round(sum(model) / len(model), 3), "real_mean": round(sum(real) / len(real), 3),
                      "keep_share": round(sum(x >= keep_cut for x in model) / len(model), 3),
                      "reject_share": round(sum(x <= reject_cut for x in model) / len(model), 3),
                      "real_beats_median_candidate": round(sum(
                          r["real"] > sorted(r["candidates"])[len(r["candidates"]) // 2] for r in result.values()
                      ) / len(result), 3)}))
    print(f"wrote {out / 'judge_grades.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", default="judge")
    t.add_argument("--checkpoint", default=str(st.PROTOTYPE))
    t.add_argument("--train-layers", type=int, default=2)
    t.add_argument("--hidden", type=int, default=256)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--head-lr", type=float, default=1e-3)
    t.add_argument("--eval-every", type=int, default=200)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda")
    t.add_argument("--val-share", type=float, default=0.1)
    t.add_argument("--contrast", type=float, default=0.0, help="weight of the swap/truncate ranking loss")
    t.add_argument("--contrast-batch", type=int, default=64)
    t.add_argument("--feats", action="store_true", help="add context-fit features from the frozen base model")
    t.add_argument("--feature-batch-size", type=int, default=16)
    t.add_argument("--cuda-memory-fraction", type=float, default=0.45,
                   help="allocator limit as a share of GPU memory, leaving room for the desktop")
    t.add_argument("--rank", type=float, default=0.0, help="weight of the same-conversation ranking loss")
    t.add_argument("--rank-batch", type=int, default=64)
    t.add_argument("--extra-rounds", nargs="*", default=[], help="more graded self-train rounds to train on")
    p = sub.add_parser("probe")
    p.add_argument("--judge", required=True)
    p.add_argument("--show", type=int, default=20)
    p.add_argument("--device", default="cuda")
    g = sub.add_parser("grade")
    g.add_argument("--judge", required=True)
    g.add_argument("--round", default="round1b")
    g.add_argument("--batch-size", type=int, default=512)
    g.add_argument("--device", default="cuda")
    args = ap.parse_args()
    {"train": train, "probe": probe, "grade": grade}[args.step](args)


if __name__ == "__main__":
    main()
