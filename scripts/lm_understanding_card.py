"""General message-understanding scorecard for a TomCat LM checkpoint (no task labels).

Local research only (2026-11-23). AJ: improve general understanding of members' messages before any task-specific
heads (feeding, sub requests, spam). Every number comes from server-chat validation sessions (corpus_v2 split
"val"), which MuonKahuna never trained on. Moments: a val message (the target) with up to 8 earlier messages that
fit in the model's window.

1. Next-message loss and context gain: nats per token of the target's text given its earlier messages, and how many
   nats per token the earlier messages save against the header alone. How much the model uses the conversation.
2. Next-message selection, 1 of 10 (Lowe et al. 2015, Ubuntu Dialogue Corpus "R@1 of 10"): pick the real target out
   of it plus 9 distractors. Score = log p(candidate | conversation) - log p(candidate | header only), i.e.
   pointwise mutual information, which ranks like p(conversation | candidate) and does not just favor short, common
   messages (raw log p is reported too). All candidates get the target's speaker tag and no reply/quote tags.
   - easy: distractors are messages from other val sessions;
   - hard: distractors are other messages of the SAME session (same people, topic and slang), never one shown in
     the context. Tests whether it follows this conversation, not just the channel's topic.
3. Embedding retrieval, 1 of 100: each message encoded alone (after <bos> only, same speaker tag, no reply tag); its mean-pooled hidden state (middle and last layer,
   mean-centered) retrieves the message that answered it among 100 (the real one + 99 from other moments). This is
   the embedding space future task heads would sit on; plain left-to-right models are known to be weak here (the
   LLM2Vec paper's starting point), so it is the baseline an encoder branch should beat.

4. Message-purpose test: what is a message doing (question, sub request, offer, sighting, concern, thanks, joke,
   greeting, announcement, spam)? 140 messages written for the test (scripts/lm_purpose_items.py, no member text),
   wording varied within a purpose so key words don't give it away. Leave-one-out nearest centroid on the
   mean-centered message vectors; vs TF-IDF. (Replaced a channel-guessing test: the bot already knows the channel.)
5. Hidden-cat test: messages naming exactly one cat, the name replaced by "the cat"; val messages find their cat
   among train messages by 10 nearest neighbors, from the rest of the text alone; vs TF-IDF.
Tests 4 and 5 are never trained on by the encoder branch (its contrastive step only pairs a message with itself).

Intervals: 95% bootstrap over sessions (tests 1-3). Aggregate numbers only; member text is never printed or written.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_understanding_card.py --name muonkahuna
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_llm2vec
import lm_purpose_items
import lm_sample
import lm_train
import lm_watch
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
CORPUS = PRIVATE / "corpus_v2"
MUON = PRIVATE / "experiments" / "muon_s2_ccc_12k" / "model_best.pt"
OUT = PRIVATE / "analysis" / "understanding"
HISTORY, MAX_TARGET, DISTRACTORS, POOL = 8, 48, 9, 100


def header(tokenizer, row):
    return tokenizer.session_tokens({**row, "cats": [], "msgs": []})[:-1]  # drop <eos>


def message(tokenizer, m, speaker=None, plain=False):
    """One message's tokens. plain: text only (candidate form, no reply/quote/photo tags)."""
    toks = tokenizer.session_tokens({"year": 2026, "channel": "x", "cats": [],
                                     "msgs": [{**m, "s": speaker or m["s"]} if not plain else
                                              {"s": speaker or m["s"], "text": m["text"]}]}, tags=False)
    return toks[2:-1]  # drop <bos> <yYYYY> and <eos>


def usable(m):
    t = m.get("text", "").strip()
    return len(t.split()) >= 2 and not m.get("photo") and not m.get("img") and not lm_train.is_bot_command(t)


def build_moments(tokenizer, count, seed, window=256, history=HISTORY):
    sessions = [r for r in lm_train.read_jsonl(CORPUS / "sessions.jsonl") if r["split"] == "val"]
    rng = random.Random(seed)
    cands = []
    for si, row in enumerate(sessions):
        for i, m in enumerate(row["msgs"]):
            if i >= 1 and usable(m) and usable(row["msgs"][i - 1]):
                cands.append((si, i))
    rng.shuffle(cands)
    moments, by_session = [], defaultdict(list)
    for si, i in cands:
        if len(moments) == count:
            break
        row = sessions[si]
        head = header(tokenizer, row)
        target = message(tokenizer, row["msgs"][i], plain=True)
        if len(target) - 1 > MAX_TARGET:
            continue
        budget = window - MAX_TARGET - 1 - len(head)
        ctx, first = [], i
        for k in range(i - 1, max(-1, i - 1 - history), -1):
            piece = message(tokenizer, row["msgs"][k])
            if len(ctx) + len(piece) > budget:
                break
            ctx, first = piece + ctx, k
        shown = {lm_watch.copy_key(row["msgs"][k]["text"]) for k in range(first, i)}
        real_key = lm_watch.copy_key(row["msgs"][i]["text"])
        hard = [k for k in range(len(row["msgs"])) if not first <= k <= i and usable(row["msgs"][k])
                and lm_watch.copy_key(row["msgs"][k]["text"]) not in shown | {real_key}
                and len(message(tokenizer, row["msgs"][k], plain=True)) - 1 <= MAX_TARGET]
        moments.append({"session": si, "i": i, "head": head, "ctx": ctx, "n_ctx": i - first,
                        "speaker": row["msgs"][i]["s"], "target": target, "key": real_key,
                        "hard": rng.sample(hard, DISTRACTORS) if len(hard) >= DISTRACTORS else None,
                        # neutral form for embeddings: same speaker tag, no reply tag (they would give away the pair)
                        "query": message(tokenizer, row["msgs"][i - 1], speaker=1, plain=True),
                        "answer": message(tokenizer, row["msgs"][i], speaker=1, plain=True)})
    # easy distractors: targets of moments from other sessions (text re-tagged with this moment's speaker)
    for mo in moments:
        picks = []
        while len(picks) < DISTRACTORS:
            other = moments[rng.randrange(len(moments))]
            if other["session"] != mo["session"] and other["key"] != mo["key"] and other not in picks:
                picks.append(other)
        mo["easy"] = [[f"<s{mo['speaker']}>"] + o["target"][1:] for o in picks]
        row = sessions[mo["session"]]
        mo["hard"] = (None if mo["hard"] is None else
                      [message(tokenizer, row["msgs"][k], speaker=mo["speaker"], plain=True) for k in mo["hard"]])
    return moments, len(sessions)


@torch.inference_mode()
def logprobs(model, tokenizer, seqs, device, batch=48):
    """Sum and count of log p over each (prefix, scored) pair's scored tokens."""
    order = sorted(range(len(seqs)), key=lambda k: len(seqs[k][0]) + len(seqs[k][1]))
    pad = tokenizer.id["<pad>"]
    out = [None] * len(seqs)
    for b in range(0, len(order), batch):
        group = order[b:b + batch]
        rows = [[tokenizer.id[t] for t in seqs[k][0] + seqs[k][1]] for k in group]
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        for r, row in enumerate(rows):
            ids[r, :len(row)] = torch.tensor(row)
        ids = ids.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ids[:, :-1])
        # one row at a time: a full-batch float32 log_softmax over the vocabulary ran out of GPU memory on the
        # 6 GB laptop (2026-11-24); same numbers, lower peak.
        lp = torch.stack([logits[r].float().log_softmax(-1).gather(-1, ids[r, 1:, None])[..., 0]
                          for r in range(len(rows))]).cpu()
        for r, k in enumerate(group):
            start, end = len(seqs[k][0]), len(rows[r])
            out[k] = (lp[r, start - 1:end - 1].sum().item(), end - start)
    return out


@torch.inference_mode()
def embeddings(model, tokenizer, heads_and_msgs, device, layers, bidirectional=False, batch=64):
    """Mean-pooled hidden states over each message's tokens (encoded alone after its header), per layer."""
    pad = tokenizer.id["<pad>"]
    out = {l: [None] * len(heads_and_msgs) for l in layers}
    order = sorted(range(len(heads_and_msgs)), key=lambda k: sum(map(len, heads_and_msgs[k])))
    for b in range(0, len(order), batch):
        group = order[b:b + batch]
        rows = [[tokenizer.id[t] for t in heads_and_msgs[k][0] + heads_and_msgs[k][1]] for k in group]
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        for r, row in enumerate(rows):
            ids[r, :len(row)] = torch.tensor(row)
        ids = ids.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            states = lm_llm2vec.states(model, ids, ids != pad, layers, bidirectional)
        for l in layers:
            s = states[l].float().cpu()
            for r, k in enumerate(group):
                start, end = len(heads_and_msgs[k][0]), len(rows[r])
                out[l][k] = s[r, start:end].mean(0)
    return {l: torch.stack(v) for l, v in out.items()}


def plain_tokens(tokenizer, text):
    """<s1> text <eom>, the neutral form every embedding test uses (after <bos>)."""
    return tokenizer.session_tokens({"year": 2026, "channel": "x", "cats": [], "msgs": [{"s": 1, "text": text}]},
                                    tags=False)[2:-1]


def tfidf_matrix(tokenizer, msgs, idf=None):
    m = torch.zeros(len(msgs), len(tokenizer.vocab))
    for r, toks in enumerate(msgs):
        for t in toks[1:-1]:
            m[r, tokenizer.id[t]] += 1
    if idf is None:
        idf = torch.log((len(msgs) + 1) / (1 + (m > 0).sum(0).float()))
    return m * idf, idf


def cat_data(tokenizer, seed, min_gallery=20, min_query=5, per_cat=200, max_query=50):
    """Hidden-cat test: messages naming exactly one cat, with the name replaced by "the cat". Val messages (queries)
    look for their cat among train messages (gallery) by nearest neighbors: only the rest of the text (looks,
    places, habits, who feeds it) can tell which cat it is."""
    cats = sorted(tokenizer.protected, key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(re.escape(c) for c in cats) + r")\b", re.I)
    by = {"train": defaultdict(list), "val": defaultdict(list)}
    for r in lm_train.read_jsonl(CORPUS / "sessions.jsonl"):
        if r["split"] not in by:
            continue
        for m in r["msgs"]:
            t = m.get("text", "")
            if not usable(m) or len(t.split()) < 4:
                continue
            found = {x.lower() for x in pattern.findall(t)}
            if len(found) == 1:
                by[r["split"]][found.pop()].append(pattern.sub("the cat", t))
    keep = sorted(c for c in by["val"] if len(by["val"][c]) >= min_query and len(by["train"][c]) >= min_gallery)
    rng = random.Random(seed)
    gallery = [(t, k) for k, c in enumerate(keep) for t in rng.sample(by["train"][c], min(per_cat, len(by["train"][c])))]
    queries = [(t, k) for k, c in enumerate(keep) for t in by["val"][c][:max_query]]
    return gallery, queries, len(keep)


def centroid_loo(x, y, center=True):
    """Leave-one-out nearest centroid (cosine): each item is compared with every purpose's mean vector, its own
    purpose's mean computed without it."""
    if center:
        x = x - x.mean(0)
    x = F.normalize(x, dim=-1)
    classes = int(y.max()) + 1
    sums = torch.zeros(classes, x.shape[1]).index_add_(0, y, x)
    counts = torch.bincount(y, minlength=classes).float()
    hits, per_class = [], defaultdict(list)
    for i in range(len(x)):
        cent = sums.clone()
        cent[y[i]] -= x[i]
        n = counts.clone()
        n[y[i]] -= 1
        pred = (F.normalize(cent / n[:, None], dim=-1) @ x[i]).argmax().item()
        hits.append(pred == y[i].item())
        per_class[y[i].item()].append(pred == y[i].item())
    return {"accuracy": round(sum(hits) / len(hits), 4),
            "by_purpose": {k: round(sum(v) / len(v), 3) for k, v in sorted(per_class.items())}}


def knn_accuracy(gal, gy, qry, qy, k=10, center=True):
    if center:
        mu = gal.mean(0)
        gal, qry = gal - mu, qry - mu
    sims = F.normalize(qry, dim=-1) @ F.normalize(gal, dim=-1).T
    top = sims.topk(k, dim=1).indices
    votes = torch.zeros(len(qry), int(gy.max()) + 1)
    votes.scatter_add_(1, gy[top], torch.ones(top.shape))
    pred = votes.argmax(1)
    per_class = [(pred[qy == c] == c).float().mean().item() for c in qy.unique()]
    return {"accuracy": round((pred == qy).float().mean().item(), 4),
            "balanced_accuracy": round(sum(per_class) / len(per_class), 4)}


def understanding_probes(model, tokenizer, device, bidirectional, seed):
    """Tests 4 and 5 (the encoder branch never trains on either)."""
    last = len(model.blocks)

    def embed(texts):
        return embeddings(model, tokenizer, [(["<bos>"], plain_tokens(tokenizer, t)) for t in texts], device, [last],
                          bidirectional)[last].clone()  # out of inference mode, for the probe fit

    out = {}
    names = list(lm_purpose_items.PURPOSES)
    items = [(t, k) for k, p in enumerate(names) for t in lm_purpose_items.PURPOSES[p]]
    y = torch.tensor([k for _, k in items])
    tf, _ = tfidf_matrix(tokenizer, [plain_tokens(tokenizer, t) for t, _ in items])
    model_res, tf_res = centroid_loo(embed([t for t, _ in items]), y), centroid_loo(tf, y, center=False)
    for r in (model_res, tf_res):
        r["by_purpose"] = {names[k]: v for k, v in r["by_purpose"].items()}
    out["purpose"] = {"purposes": len(names), "items": len(items), "chance": round(1 / len(names), 4),
                      "model": model_res, "tfidf": tf_res}
    gal, qry, n = cat_data(tokenizer, seed)
    gy, qy = torch.tensor([y for _, y in gal]), torch.tensor([y for _, y in qry])
    tg, idf = tfidf_matrix(tokenizer, [plain_tokens(tokenizer, t) for t, _ in gal])
    tq, _ = tfidf_matrix(tokenizer, [plain_tokens(tokenizer, t) for t, _ in qry], idf)
    out["hidden_cat"] = {"cats": n, "gallery": len(gal), "queries": len(qry), "chance": round(1 / n, 4),
                         "model": knn_accuracy(embed([t for t, _ in gal]), gy, embed([t for t, _ in qry]), qy),
                         "tfidf": knn_accuracy(tg, gy, tq, qy, center=False)}
    return out


def boot(values_by_session, resamples=1000, seed=0):
    """Mean and 95% interval, resampling whole sessions."""
    keys = list(values_by_session)
    flat = [v for k in keys for v in values_by_session[k]]
    rng = np.random.default_rng(seed)
    sums = np.array([sum(values_by_session[k]) for k in keys])
    counts = np.array([len(values_by_session[k]) for k in keys])
    stats = []
    for _ in range(resamples):
        pick = rng.integers(0, len(keys), len(keys))
        stats.append(sums[pick].sum() / counts[pick].sum())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean": round(float(np.mean(flat)), 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "n": len(flat)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=MUON)
    ap.add_argument("--name", required=True)
    ap.add_argument("--moments", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1771)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=48, help="sequences per forward pass (lower if the GPU runs out of memory)")
    ap.add_argument("--window", type=int, default=256, help="context tokens shown (256 = every model can take it)")
    ap.add_argument("--history", type=int, default=HISTORY, help="most earlier messages shown")
    args = ap.parse_args()
    t0 = time.perf_counter()
    device = torch.device(args.device)
    tokenizer = Tokenizer.load(CORPUS / "tokenizer_6000.json")
    model, step = lm_sample.load_model(args.checkpoint, tokenizer, device)
    assert model.cfg.max_length >= args.window
    moments, n_sessions = build_moments(tokenizer, args.moments, args.seed, args.window, args.history)
    print(f"{len(moments)} moments from {len({m['session'] for m in moments})} of {n_sessions} val sessions", flush=True)

    bidirectional = lm_llm2vec.is_bidirectional(args.checkpoint)
    if bidirectional:
        print("bidirectional encoder: next-message tests skipped (they need a left-to-right model)", flush=True)
    # 1 + 2: one batch of (prefix, scored) pairs; scored = text tokens + <eom> after the speaker tag
    seqs, index = [], {}

    def add(key, prefix, cand):
        if key not in index:
            index[key] = len(seqs)
            seqs.append((prefix + cand[:1], cand[1:]))
        return index[key]

    for n, mo in enumerate(moments):
        sets = {"real": [mo["target"]], "easy": mo["easy"], "hard": mo["hard"] or []}
        mo["ids"] = {}
        for kind, cands in sets.items():
            mo["ids"][kind] = [(add(("c", n, tuple(c)), mo["head"] + mo["ctx"], c),
                                add(("u", tuple(mo["head"]), tuple(c)), mo["head"], c)) for c in cands]
    if bidirectional:
        seqs = []
    print(f"scoring {len(seqs)} sequences", flush=True)
    lp = logprobs(model, tokenizer, seqs, device, batch=args.batch)

    nll_ctx, nll_bare, gain = defaultdict(list), defaultdict(list), defaultdict(list)
    sel = {k: defaultdict(list) for k in ("easy_pmi", "easy_logp", "hard_pmi", "hard_logp")}
    for mo in (() if bidirectional else moments):
        s = mo["session"]
        (c, u), = mo["ids"]["real"]
        (lc, nc), (lu, _) = lp[c], lp[u]
        nll_ctx[s].append(-lc / nc)
        nll_bare[s].append(-lu / nc)
        if mo["n_ctx"] >= 1:
            gain[s].append((lc - lu) / nc)
        for kind in ("easy", "hard"):
            if not mo["ids"][kind]:
                continue
            allc = mo["ids"]["real"] + mo["ids"][kind]
            pmi = [lp[c][0] - lp[u][0] for c, u in allc]
            raw = [lp[c][0] for c, _ in allc]
            sel[f"{kind}_pmi"][s].append(float(pmi[0] > max(pmi[1:])))
            sel[f"{kind}_logp"][s].append(float(raw[0] > max(raw[1:])))

    # 3: embedding retrieval, query = the message before the target, answer = the target, each encoded alone after
    # <bos> only (no channel/year tags, which would let same-channel pairs match without reading the text)
    layers = sorted({len(model.blocks) // 2, len(model.blocks)})
    q = embeddings(model, tokenizer, [(["<bos>"], mo["query"]) for mo in moments], device, layers, bidirectional)
    a = embeddings(model, tokenizer, [(["<bos>"], mo["answer"]) for mo in moments], device, layers, bidirectional)
    # floor: TF-IDF word overlap over the same tokens (no model), so the embeddings' number has a baseline
    def tfidf(msgs):
        m = torch.zeros(len(msgs), len(tokenizer.vocab))
        for r, toks in enumerate(msgs):
            for t in toks[1:-1]:  # text tokens only (no speaker tag / <eom>)
                m[r, tokenizer.id[t]] += 1
        return m
    tq, ta = tfidf([mo["query"] for mo in moments]), tfidf([mo["answer"] for mo in moments])
    idf = torch.log((2 * len(moments) + 1) / (1 + ((tq > 0).sum(0) + (ta > 0).sum(0)).float()))
    q["tfidf"], a["tfidf"] = tq * idf, ta * idf
    rng = random.Random(args.seed)
    order = list(range(len(moments)))
    rng.shuffle(order)
    retrieval = {}
    for l in [*layers, "tfidf"]:
        qs, as_ = (q[l], a[l]) if l == "tfidf" else (q[l] - q[l].mean(0), a[l] - a[l].mean(0))
        qs, as_ = F.normalize(qs, dim=-1), F.normalize(as_, dim=-1)
        r1, r10, mrr = defaultdict(list), defaultdict(list), defaultdict(list)
        for b in range(0, len(order) - POOL + 1, POOL):
            pool = order[b:b + POOL]
            sims = qs[pool] @ as_[pool].T
            ranks = (sims > sims.diag()[:, None]).sum(1)  # 0 = the real answer is first
            for k, rk in zip(pool, ranks.tolist()):
                s = moments[k]["session"]
                r1[s].append(float(rk == 0))
                r10[s].append(float(rk < 10))
                mrr[s].append(1 / (rk + 1))
        retrieval[l if l == "tfidf" else f"layer_{l}"] = {"r_at_1_of_100": boot(r1), "r_at_10_of_100": boot(r10), "mrr": boot(mrr)}

    probes = understanding_probes(model, tokenizer, device, bidirectional, args.seed)
    card = {"name": args.name, "checkpoint": str(args.checkpoint), "step": step, "moments": len(moments),
            "seed": args.seed, "history_messages": HISTORY,
            "mean_earlier_messages": round(sum(m["n_ctx"] for m in moments) / len(moments), 2),
            "attention": "bidirectional" if bidirectional else "causal",
            "next_message": None if bidirectional else {
                "nats_per_token_with_context": boot(nll_ctx), "nats_per_token_header_only": boot(nll_bare),
                "context_gain_nats_per_token": boot(gain)},
            "selection_1_of_10": None if bidirectional else {k: boot(v) for k, v in sel.items()},
            "embedding_retrieval": retrieval,
            "message_purpose": probes["purpose"], "hidden_cat_knn": probes["hidden_cat"],
            "chance": {"selection_r1": 0.1, "retrieval_r1": 1 / POOL, "retrieval_r10": 10 / POOL},
            "seconds": round(time.perf_counter() - t0)}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.name}.json"
    path.write_text(json.dumps(card, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(card, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
