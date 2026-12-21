"""Nerman's live reply picker, distilled from the 1.7B judge (local research, 2026-11-28; tomcat_lm_pins.md pin 17).

AJ 2026-11-27: "distill the 1.7B judge for the live picking ... so that we can do quality best-of-n calculations
with nerman". j17_final (reply_judge/j17_final, LoRA on Skywork-Reward-V2-Qwen3-1.7B) reads plain text and is too
heavy to run 16 times per dashboard reply; the old small judges use the 6,000-word vocabulary. The student is a
small head on Nerman's own frozen layers: one extra Nerman pass per try, same vocabulary.

  sample    Nerman writes --n tries per moment of the given rounds (dashboard decoding: contrast 1.0, T 0.6,
            top-p 0.9, chat bans, copies of the chat dropped) -> POOL.jsonl + INPUTS.jsonl (j17's plain-text
            inputs, for lm_judge17_score.py score). The chat is the moment's window from Nerman's own server
            corpus (nerman/server/sessions.jsonl: channel "other", member names as Nerman trained on them).
  features  Frozen Nerman features of every try in POOL(s) -> FEATURES.pt: mean and last-token hidden state of
            the reply at blocks 12 and 20, plus nats/token with the chat, without it, and the token count.
            Tries from other models' pools (6,000-word vocab) are re-tokenized from their text.
  train     Fit the head on FEATURES + j17 SCORES: listwise loss within each moment against j17's scores, a
            little MSE, and soft BCE on j17's narrow flags (contradicts, repeats, nonsense) -> HEAD.pt.
  eval      Best-of-16 / best-of-4 picks on held-out moments by the student vs j17 itself vs random, scored by
            j17 (score of the pick, flagged picks, picks that copy the chat) -> report json + a pool for
            lm_shortcut_check.py (arms student / judge / random).
  aj        Pair agreement with AJ's star grades (judge17_data.jsonl, model replies; j17's own 5-fold number is
            62%). The student never trained on AJ's grades, so this is fully held out.

Live: lm_watch.chat_reply with {"picker": HEAD.pt} in the model's CHAT_SETTINGS (nerman_picker()).
Local research only; prints aggregates, never member text.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_nerman_picker.py sample --rounds mk_distill --out P
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j  # noqa: E402
import lm_sample  # noqa: E402
import lm_selftrain as st  # noqa: E402
import lm_watch  # noqa: E402
from lm_tokenizer import Tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
NERMAN = PRIVATE / "experiments" / "nerman_s2_ccc" / "model_best.pt"
TOKENIZER = PRIVATE / "nerman" / "tokenizer_nerman.json"
SESSIONS = PRIVATE / "nerman" / "server" / "sessions.jsonl"
TEMPERATURE, TOP_P, MAX_TOKENS, CONTRAST = 0.6, 0.9, 80, 1.0
LAYERS = (11, 19)  # 0-based block outputs (Nerman has 20 blocks)
WHY = ("generic", "specific", "wrong", "botlike", "contradicts", "repeats", "funny", "natural", "overdone", "nonsense")
FLAGS = ("contradicts", "repeats", "nonsense")
J17_TH = json.loads((PRIVATE / "reply_judge" / "j17_final" / "why_thresholds.json").read_text())
# The dashboard picker's non-judge terms (MuonKahuna's CHAT_SETTINGS, lm_pick_eval.pick_bonus).
LENGTH_BONUS, ECHO, SELF_REPEAT, NEW_CAT = 0.5, 0.5, 3.0, 3.0


def load_nerman(device, path=NERMAN):
    tok = Tokenizer.load(TOKENIZER)
    model, step = lm_sample.load_model(Path(path), tok, device)
    return model, tok, step


def fingerprint(token_weight):
    """Identifies a Nerman checkpoint by its token embedding (never quantized, so an int8 copy matches too)."""
    w = token_weight.detach().double()
    return [round(float(w.sum()), 4), round(float(w.abs().sum()), 2), [round(float(v), 5) for v in w[1, :8]]]


def checkpoint_fingerprint(path):
    path = Path(path)
    if path.is_dir():
        path = path / "model.pt" if (path / "model.pt").exists() else path / "checkpoint.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    return fingerprint(saved["state_dict"]["token.weight"])


def load_sessions():
    with SESSIONS.open(encoding="utf-8") as f:
        return {s["id"]: s for s in map(json.loads, f)}


def nerman_context(item, sessions):
    """The moment's chat window from Nerman's server corpus (same messages and speakers as the prompt; the text
    keeps the member names Nerman trained on). Falls back to the prompt's own context."""
    sid, _, k = item["id"].rpartition(":")
    s = sessions.get(sid)
    if s is None or not k.isdigit():
        return item["context"]
    k, n = int(k), len(item["context"])
    msgs = s["msgs"][max(0, k - n):k]
    if [m["s"] for m in msgs] != [m["s"] for m in item["context"]]:
        return item["context"]
    return [{key: m[key] for key in ("s", "text", "re", "img", "photo", "quote") if key in m} for m in msgs]


def moment_prefix(tok, item, sessions, limit):
    session = {"year": item["year"], "channel": "other", "msgs": nerman_context(item, sessions)}
    opener = st.opener_tokens(item)
    head = tok.session_tokens(session, tags=True)[:-1]
    return lm_sample.fit(head + opener, limit - MAX_TOKENS), opener


def reply_tokens(tok, text):
    """Reply tokens for a try written by another model (text only)."""
    return tok.tokens(text) + ["<eom>"]


# ---------------------------------------------------------------- features (offline and live)

def bare_of(prefix):
    """Header + the reply opener, no chat (as lm_watch.score_candidates' gain uses)."""
    first = next(i for i, t in enumerate(prefix) if lm_sample.is_speaker(t))
    tail = prefix[-3:] if len(prefix) >= 3 and prefix[-2] == "<re>" else prefix[-1:]
    return prefix[:first] + tail


@torch.inference_mode()
def _pass(model, prefix_ids, replies, device, pad):
    """Hidden states at LAYERS for prefix + each reply (right padded), and reply-token nats under the model."""
    p = len(prefix_ids)
    width = p + max(map(len, replies))
    ids = torch.full((len(replies), width), pad, dtype=torch.long)
    for i, r in enumerate(replies):
        ids[i, :p] = torch.tensor(prefix_ids)
        ids[i, p:p + len(r)] = torch.tensor(r)
    ids = ids.to(device)
    keep = {}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        x, factors, mask = model.prepare(ids)
        x = model.walk(x, lambda layer, block, q, k, v: block.causal_attention(q, k, v, factors, mask),
                       each=lambda layer, h: keep.__setitem__(layer, h[:, p:]) if layer in LAYERS else None)
        logits = model.head(x[:, p - 1:-1]).float()
    lp = torch.log_softmax(logits, -1).gather(-1, ids[:, p:, None]).squeeze(-1)
    return {k: v.float() for k, v in keep.items()}, lp


def features(model, tok, prefix, replies, device, bs=16):
    """[len(replies), 4 * width + 4] float tensor (CPU): per layer the mean reply-token state and the last token's
    (<eom>) state, then nats/token with the chat, without it, their difference, ln(tokens)."""
    pad = tok.id["<pad>"]
    pre = [tok.id.get(t, tok.id["<unk>"]) for t in prefix]
    bare = [tok.id.get(t, tok.id["<unk>"]) for t in bare_of(prefix)]
    out = []
    for k in range(0, len(replies), bs):
        chunk = [[tok.id.get(t, tok.id["<unk>"]) for t in r] for r in replies[k:k + bs]]
        hid, lp = _pass(model, pre, chunk, device, pad)
        _, lpb = _pass(model, bare, chunk, device, pad)
        lens = torch.tensor([len(r) for r in chunk], device=lp.device)
        m = (torch.arange(lp.shape[1], device=lp.device)[None] < lens[:, None]).float()
        nll = -(lp * m).sum(1) / lens
        nllb = -(lpb * m).sum(1) / lens
        parts = []
        for layer in LAYERS:
            h = hid[layer]
            parts.append((h * m[..., None]).sum(1) / lens[:, None])
            parts.append(h[torch.arange(len(chunk)), lens - 1])
        parts.append(torch.stack([nll, nllb, nllb - nll, lens.float().log()], 1))
        out.append(torch.cat(parts, 1).cpu())
    return torch.cat(out)


# ---------------------------------------------------------------- the head

class Head(nn.Module):
    def __init__(self, dim, hidden=512, dropout=0.1):
        super().__init__()
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout))
        self.out = nn.Linear(hidden, 1 + len(FLAGS))

    def forward(self, x):
        y = self.out(self.net((x - self.mu) / self.sd))
        return y[:, 0], y[:, 1:]


def load_head(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    head = Head(saved["dim"], saved["hidden"])
    head.load_state_dict(saved["state_dict"])
    return head.to(device).eval(), saved


# ---------------------------------------------------------------- pick rule (shared by eval and live)

def overlap(a, b):
    x, y = set(a.lower().split()), set(b.lower().split())
    return len(x & y) / max(1, len(x))


def copies_chat(reply, chat_texts):
    """lm_judge17_repick.copies_chat: 4+ words and 70%+ of them in one chat message."""
    return len(reply.split()) >= 4 and any(overlap(reply, t) >= 0.7 for t in chat_texts)


def pick_bonus(tok, context, text, text_tokens):
    recent = {w for m in context[-3:] for w in lm_watch.content_words(m["text"])}
    bonus = LENGTH_BONUS * math.log(max(1, len(set(text.split()))))
    bonus -= ECHO * lm_watch.repeat_share(text, recent)
    if not lm_watch.is_meow(text):
        words = lm_watch.content_words(text)
        if len(words) > 1:
            bonus -= SELF_REPEAT * (1 - len(set(words)) / len(words))
    chat_cats = {t for m in context for t in tok.tokens(m["text"]) if t in tok.protected}
    if any(t in tok.protected and t not in chat_cats for t in text_tokens):
        bonus -= NEW_CAT
    return bonus


def choose(scores, flagged, bonus, scale):
    """Index of the pick: unflagged tries only (all, if every try is flagged), max of score * scale + bonus."""
    keep = [k for k in range(len(scores)) if not flagged[k]] or list(range(len(scores)))
    return max(keep, key=lambda k: scores[k] * scale + bonus[k])


LIVE = {"key": None, "head": None, "saved": None}


def live_judge(path, model, tokenizer, prefix, chat_texts, spread):
    """Callable for lm_watch.score_candidates' judge (reply text tokens + <eom> -> scores): the head's score in
    its own SDs times spread (score_candidates divides by spread), minus 100 for a try the head flags or that
    copies 70%+ of a chat message, so a flagged try only wins when every try is flagged."""
    path = Path(path)
    key = (str(path.resolve()), path.stat().st_mtime_ns)
    if LIVE["key"] != key:
        head, saved = load_head(path)
        LIVE.update(key=key, head=head, saved=saved, base=None)
    head, saved = LIVE["head"], LIVE["saved"]
    device = next(model.parameters()).device
    # The head reads the frozen Nerman it was trained on. When the chat model is that checkpoint (int8 copies too,
    # matched by the token embedding) it reads the chat model's own layers; otherwise it loads that checkpoint.
    probe = model.blocks[0]
    if LIVE["base"] is None or LIVE["base"][1] is not probe:
        if saved.get("token_fingerprint") == fingerprint(model.token.weight):
            LIVE["base"] = (model, probe)
        else:
            base, _, _ = load_nerman(device, saved["checkpoint"])
            same = (isinstance(probe.proj, nn.Linear) and torch.equal(base.blocks[0].proj.weight, probe.proj.weight)
                    and torch.equal(base.blocks[-1].down.weight, model.blocks[-1].down.weight))
            LIVE["base"] = (model if same else base, probe)
    model = LIVE["base"][0]
    head = head.to(device)
    cut = [saved["flag_cutoffs"][f]["cutoff"] for f in FLAGS]

    def score(replies):
        x = features(model, tokenizer, prefix, [r[:MAX_TOKENS] for r in replies], device)
        s, f = predict(head, x, device)
        out = []
        for k, r in enumerate(replies):
            text = tokenizer.decode([t for t in r if t != "<eom>"])
            flagged = copies_chat(text, chat_texts) or any(float(f[k, c]) >= cut[c] for c in range(len(FLAGS)))
            out.append(float(s[k]) / saved["score_sd"] * spread - (100.0 if flagged else 0.0))
        return out
    return score


# ---------------------------------------------------------------- sample

def clean_tail(path):
    """Drop a half-written last line (a killed run), so appending stays valid jsonl."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def write_inputs(pool, rounds, out):
    """j17's plain-text inputs for a pool (lm_judge17_score.py score)."""
    import lm_judge_auto as auto
    import lm_rm_data
    items = {it["id"]: it for r in rounds for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    with out.open("w", encoding="utf-8") as f:
        for rec in j.read_jsonl(pool):
            f.write(json.dumps({"id": rec["id"], "convo": lm_rm_data.convo_text(items[rec["id"]]),
                                "replies": [j.one_line(auto.reply_text({"text": c["text"]})) for c in rec["candidates"]]},
                               ensure_ascii=False) + "\n")


def cmd_merge(args):
    """Merge sampler shards (first copy of each moment wins) and write the matching j17 inputs."""
    seen, n = set(), 0
    with args.out.open("w", encoding="utf-8") as f:
        for path in args.parts:
            clean_tail(path)
            for line in path.open(encoding="utf-8"):
                if line.strip() and (rid := json.loads(line)["id"]) not in seen:
                    seen.add(rid)
                    f.write(line if line.endswith("\n") else line + "\n")
                    n += 1
    write_inputs(args.out, args.rounds, args.inputs)
    print(json.dumps({"moments": n, "out": str(args.out), "inputs": str(args.inputs)}), flush=True)


def cmd_sample(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)  # parallel samplers on one laptop: keep each one's CPU share small
    model, tok, step = load_nerman(device, args.checkpoint)
    if args.int8:  # CPU only (dynamic int8)
        import lm_nerman_quant
        model = lm_nerman_quant.int8_model(model, tok, args.int8)
    sessions = load_sessions()
    import lm_judge_auto as auto
    import lm_rm_data
    items = [it for r in args.rounds for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")]
    items = list({it["id"]: it for it in items}.values())[: args.limit or None]
    if args.shard:  # "i/n": every n-th moment, for parallel samplers (decoding is CPU-bound)
        i, n_sh = map(int, args.shard.split("/"))
        items = [it for k, it in enumerate(items) if k % n_sh == i]
    done = set()
    for path in [args.out, *args.skip]:
        if path.exists():
            clean_tail(path)
            done |= {json.loads(l)["id"] for l in path.open(encoding="utf-8") if l.strip()}
    banned = lm_sample.chat_banned_ids(tok)
    t0, n = time.perf_counter(), 0
    with args.out.open("a", encoding="utf-8") as fp, args.inputs.open("a", encoding="utf-8") as fi:
        for item in items:
            if item["id"] in done:
                continue
            gen = torch.Generator(device=device).manual_seed(random.Random(f"{item['id']}|{args.seed}").randrange(1 << 30))
            prefix, opener = moment_prefix(tok, item, sessions, model.cfg.max_length)
            rows = lm_sample.generate_replies_steered(model, tok, prefix, args.n, MAX_TOKENS, TEMPERATURE, TOP_P,
                                                      banned, gen, contrast=CONTRAST)
            ctx = nerman_context(item, sessions)
            blocked = lm_watch.copy_blocked_texts(ctx)
            cands, seen = [], set()
            for tokens in rows:
                if not tokens or len(tokens) < 2 or tuple(tokens) in seen:
                    continue
                seen.add(tuple(tokens))
                text = st.reply_text(tok, opener, tokens)
                if not text or lm_watch.copy_key(text) in blocked:
                    continue
                cands.append({"tokens": tokens, "text": text})
            fp.write(json.dumps({"arm": "nerman", "id": item["id"], "candidates": cands}, ensure_ascii=False) + "\n")
            fi.write(json.dumps({"id": item["id"], "convo": lm_rm_data.convo_text(item),
                                 "replies": [j.one_line(auto.reply_text({"text": c["text"]})) for c in cands]},
                                ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                fp.flush()
                fi.flush()
                el = time.perf_counter() - t0
                print(json.dumps({"done": n, "of": len(items) - len(done), "s_each": round(el / n, 2),
                                  "eta_min": round(el / n * (len(items) - len(done) - n) / 60, 1)}), flush=True)
    print(json.dumps({"sampled": n, "skipped_done": len(done), "step": step, "out": str(args.out)}), flush=True)


# ---------------------------------------------------------------- features

def cmd_features(args):
    """POOLS: path[=own] ...; "own" pools are Nerman's tries (use their tokens), others are re-tokenized."""
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    model, tok, step = load_nerman(device, args.checkpoint)
    if args.int8:
        import lm_nerman_quant
        model = lm_nerman_quant.int8_model(model, tok, args.int8)
    sessions = load_sessions()
    items = {it["id"]: it for r in args.rounds for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    feats, index = [], []  # index rows: (pool name, moment id, candidate k)
    t0 = time.perf_counter()
    for spec in args.pools:
        path, _, own = spec.partition("=")
        name = Path(path).stem
        recs = j.read_jsonl(Path(path))[:args.limit or None]
        for m, rec in enumerate(recs):
            cands = rec.get("candidates") or []
            if not cands or rec["id"] not in items:
                continue
            prefix, _ = moment_prefix(tok, items[rec["id"]], sessions, model.cfg.max_length)
            reps = [c["tokens"] if own else reply_tokens(tok, c["text"]) for c in cands]
            reps = [r[:MAX_TOKENS] for r in reps]
            feats.append(features(model, tok, prefix, reps, device).half())
            index += [(name, rec["id"], k) for k in range(len(cands))]
            if (m + 1) % 250 == 0:
                print(json.dumps({"pool": name, "moments": m + 1, "of": len(recs),
                                  "min": round((time.perf_counter() - t0) / 60, 1)}), flush=True)
    x = torch.cat(feats)
    torch.save({"x": x, "index": index, "layers": LAYERS, "checkpoint": str(args.checkpoint), "step": step}, args.out)
    print(json.dumps({"tries": len(index), "dim": x.shape[1], "out": str(args.out),
                      "min": round((time.perf_counter() - t0) / 60, 1)}), flush=True)


def load_features(paths):
    parts = [torch.load(p, weights_only=False) for p in paths]
    return {"x": torch.cat([f["x"] for f in parts]), "index": [r for f in parts for r in f["index"]],
            "checkpoint": parts[0]["checkpoint"], "step": parts[0]["step"]}


def load_targets(score_files):
    """{(pool name, moment id): (scores list, why list)} from lm_judge17_score.py outputs, keyed by the pool they
    scored (SCORES given as POOL_NAME=path)."""
    out = {}
    for spec in score_files:
        name, _, path = spec.partition("=")
        for r in j.read_jsonl(Path(path)):
            out[(name, r["id"])] = (r["score"], r["why"])
    return out


def grouped(feat, targets):
    """[(moment id, pool name list, x rows, j17 scores, j17 why rows)] per moment, all pools merged."""
    rows = {}
    for i, (name, mid, k) in enumerate(feat["index"]):
        t = targets.get((name, mid))
        if t is None or k >= len(t[0]):
            continue
        g = rows.setdefault(mid, ([], [], [], []))
        g[0].append(i)
        g[1].append(name)
        g[2].append(t[0][k])
        g[3].append(t[1][k])
    return [(mid, names, torch.tensor(ix), torch.tensor(s), torch.tensor(w)) for mid, (ix, names, s, w) in rows.items()]


def is_val(mid):
    return int(hashlib.sha256(mid.encode()).hexdigest(), 16) % 10 == 0


def predict(head, x, device, bs=8192):
    s, f = [], []
    with torch.inference_mode():
        for k in range(0, len(x), bs):
            a, b = head(x[k:k + bs].to(device).float())
            s.append(a.cpu())
            f.append(torch.sigmoid(b).cpu())
    return torch.cat(s), torch.cat(f)


def ranking_report(groups, x, head, device, only=None):
    """Within-moment agreement of the head with j17: Spearman, top-1 match, j17 score of the head's top try vs
    random vs j17's top (plain argmax, no flags or bonus)."""
    sp, top1, pick, rnd, best, n = [], 0, [], [], [], 0
    for mid, names, ix, s, _ in groups:
        keep = [k for k, nm in enumerate(names) if only is None or nm == only]
        if len(keep) < 2:
            continue
        ss = s[keep]
        pred, _ = predict(head, x[ix[keep]], device)
        n += 1
        top1 += int(pred.argmax() == ss.argmax())
        pick.append(float(ss[pred.argmax()]))
        rnd.append(float(ss.mean()))
        best.append(float(ss.max()))
        ra, rb = ss.argsort().argsort().float(), pred.argsort().argsort().float()
        if ra.std() > 0 and rb.std() > 0:
            sp.append(float(torch.corrcoef(torch.stack([ra, rb]))[0, 1]))
    return {"moments": n, "spearman": round(mean(sp), 4) if sp else None, "top1_match": round(top1 / max(1, n), 4),
            "j17_of_head_top": round(mean(pick), 4) if pick else None, "j17_random": round(mean(rnd), 4) if rnd else None,
            "j17_best": round(mean(best), 4) if best else None}


def cmd_train(args):
    device = torch.device(args.device)
    feat = load_features(args.features)
    x = feat["x"]
    groups = grouped(feat, load_targets(args.scores))
    train = [g for g in groups if not is_val(g[0])]
    val = [g for g in groups if is_val(g[0])]
    tr_ix = torch.cat([g[2] for g in train])
    allt = torch.cat([g[3] for g in train])
    t_mu, t_sd = float(allt.mean()), float(allt.std())
    flag_ix = [WHY.index(f) for f in FLAGS]
    torch.manual_seed(args.seed)
    head = Head(x.shape[1], args.hidden, args.dropout)
    xs = x[tr_ix].float()
    head.mu.copy_(xs.mean(0))
    head.sd.copy_(xs.std(0).clamp_min(1e-3))
    del xs
    head = head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * math.ceil(len(train) / args.moments)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps, pct_start=0.05)
    rng = random.Random(args.seed)
    log, best, best_state, step = [], -1.0, None, 0
    for ep in range(args.epochs):
        head.train()
        order = train[:]
        rng.shuffle(order)
        tot = 0.0
        for b in range(0, len(order), args.moments):
            batch = order[b:b + args.moments]
            ix = torch.cat([g[2] for g in batch])
            seg = torch.cat([torch.full((len(g[2]),), i) for i, g in enumerate(batch)]).to(device)
            t = torch.cat([g[3] for g in batch]).to(device)
            w = torch.cat([g[4] for g in batch])[:, flag_ix].to(device).float()
            s, f = head(x[ix].to(device).float())
            tz = (t - t_mu) / t_sd
            # listwise: softmax over each moment's tries, teacher temperature args.tau (in teacher SDs)
            neg = torch.full((len(batch), len(t)), -1e9, device=device)
            cols = torch.arange(len(t), device=device)
            neg[seg, cols] = 0.0
            lt = torch.log_softmax(tz[None] / args.tau + neg, 1)
            ls = torch.log_softmax(s[None] / args.tau + neg, 1)
            list_loss = -(lt.exp() * ls).sum(1).mean()
            loss = list_loss + args.mse * F.mse_loss(s, tz) + args.flag_weight * F.binary_cross_entropy_with_logits(f, w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss)
            step += 1
        head.eval()
        rep = ranking_report(val, x, head, device, only=args.nerman_pool)
        rep_all = ranking_report(val, x, head, device)
        log.append({"epoch": ep + 1, "loss": round(tot / math.ceil(len(order) / args.moments), 4),
                    "val_nerman": rep, "val_all": {k: rep_all[k] for k in ("spearman", "top1_match")}})
        print(json.dumps(log[-1]), flush=True)
        key = rep["spearman"] if rep["spearman"] is not None else rep_all["spearman"]
        if key > best:
            best, best_state = key, {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    # flag cutoffs: the student's flag probability whose firing rate on val tries matches j17's own rate
    val_ix = torch.cat([g[2] for g in val])
    val_w = torch.cat([g[4] for g in val])
    _, pf = predict(head, x[val_ix], device)
    cut = {}
    for c, name in enumerate(FLAGS):
        rate = float((val_w[:, WHY.index(name)] >= J17_TH[name]).float().mean())
        q = float(torch.quantile(pf[:, c], 1 - rate)) if rate > 0 else 1.0
        tp = ((pf[:, c] >= q) & (val_w[:, WHY.index(name)] >= J17_TH[name])).float().sum()
        cut[name] = {"cutoff": round(q, 4), "j17_rate": round(rate, 4),
                     "precision": round(float(tp / max(1, (pf[:, c] >= q).sum())), 3),
                     "recall": round(float(tp / max(1, (val_w[:, WHY.index(name)] >= J17_TH[name]).sum())), 3)}
    ps, _ = predict(head, x[val_ix], device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.cpu().state_dict(), "dim": x.shape[1], "hidden": args.hidden, "layers": LAYERS,
                "checkpoint": feat["checkpoint"], "step": feat["step"], "flags": FLAGS, "flag_cutoffs": cut,
                "token_fingerprint": checkpoint_fingerprint(feat["checkpoint"]),
                "teacher_mu": t_mu, "teacher_sd": t_sd, "score_sd": float(ps.std()), "log": log,
                "args": {k: str(v) for k, v in vars(args).items()}}, args.out)
    print(json.dumps({"best_val_spearman": round(best, 4), "flag_cutoffs": cut, "out": str(args.out)}), flush=True)


# ---------------------------------------------------------------- eval

def cmd_eval(args):
    """Held-out moments of a Nerman pool (scored by j17): best-of-16 and best-of-4 picks by each picker."""
    device = torch.device(args.device)
    head, saved = load_head(args.head, device)
    feat = load_features(args.features)
    tok = Tokenizer.load(TOKENIZER)
    sessions = load_sessions()
    items = {it["id"]: it for r in args.rounds for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    pool = {r["id"]: r for r in j.read_jsonl(args.pool)}
    inputs = {r["id"]: r for r in j.read_jsonl(args.inputs)}
    scores = {r["id"]: r for r in j.read_jsonl(args.scores)}
    name = args.pool.stem
    by = {}
    for i, (nm, mid, k) in enumerate(feat["index"]):
        if nm == name:
            by.setdefault(mid, []).append(i)
    cut = [saved["flag_cutoffs"][f]["cutoff"] for f in FLAGS]
    scale_student = 1.0 / saved["score_sd"]  # z-scored like j17 below, so the bonus terms weigh the same
    if args.val_only:
        by = {m: v for m, v in by.items() if is_val(m)}
    res = {a: {"b16": [], "b4": [], "b16_flag": [], "b4_flag": [], "b16_copy": [], "b4_copy": [], "b4_words": []}
           for a in ("student", "judge", "random", "bonus_only")}
    agree16, out_pool, out_inp, n = 0, [], [], 0
    rng = random.Random(7)
    for mid, ix in by.items():
        rec, s = pool[mid], scores.get(mid)
        if s is None or len(s["score"]) != len(rec["candidates"]) or len(ix) != len(rec["candidates"]):
            continue
        ctx = nerman_context(items[mid], sessions)
        texts = [c["text"] for c in rec["candidates"]]
        chat = [m["text"] for m in ctx]
        bonus = [pick_bonus(tok, ctx, t.lower(), [x for x in c["tokens"] if x != "<eom>"])
                 for t, c in zip(texts, rec["candidates"])]
        copy = [copies_chat(t, chat) for t in texts]
        ps, pf = predict(head, feat["x"][torch.tensor(ix)], device)
        sflag = [bool(copy[k] or any(pf[k, c] >= cut[c] for c in range(len(FLAGS)))) for k in range(len(texts))]
        jw = s["why"]
        jflag = [bool(copy[k] or any(jw[k][WHY.index(f)] >= J17_TH[f] for f in FLAGS)) for k in range(len(texts))]
        jflag_only = [any(jw[k][WHY.index(f)] >= J17_TH[f] for f in FLAGS) for k in range(len(texts))]
        js = s["score"]
        jz = [(v - saved["teacher_mu"]) / saved["teacher_sd"] for v in js]
        sz = [float(v) * scale_student for v in ps]
        pickers = {"student": lambda g: choose([sz[k] for k in g], [sflag[k] for k in g], [bonus[k] for k in g], 1.0),
                   "judge": lambda g: choose([jz[k] for k in g], [jflag[k] for k in g], [bonus[k] for k in g], 1.0),
                   "random": lambda g: rng.randrange(len(g)),
                   "bonus_only": lambda g: choose([0.0] * len(g), [copy[k] for k in g], [bonus[k] for k in g], 1.0)}
        allg = list(range(len(texts)))
        groups4 = [allg[i::4] for i in range(4) if allg[i::4]]
        picks4 = {}
        for a, f in pickers.items():
            top = allg[f(allg)]
            res[a]["b16"].append(js[top])
            res[a]["b16_flag"].append(jflag_only[top])
            res[a]["b16_copy"].append(copy[top])
            p4 = [g[f(g)] for g in groups4]
            picks4[a] = p4
            res[a]["b4"].append(mean(js[k] for k in p4))
            res[a]["b4_flag"].append(mean(jflag_only[k] for k in p4))
            res[a]["b4_copy"].append(mean(copy[k] for k in p4))
            res[a]["b4_words"].append(mean(len(texts[k].split()) for k in p4))
        agree16 += allg[pickers["student"](allg)] == allg[pickers["judge"](allg)]
        n += 1
        # pool for lm_shortcut_check.py: one arm per picker; "pick" = 1 on that picker's best-of-4 picks
        for a in ("student", "judge", "random"):
            chosen = set(picks4[a])
            # shortcut_check takes the max "pick" within each 4-group of the candidate list order; regroup
            order = [k for g in groups4 for k in g]
            out_pool.append({"arm": a, "id": mid, "candidates": [{"pick": float(k in chosen)} for k in order]})
            out_inp.append({"id": mid, "convo": inputs[mid]["convo"], "replies": [inputs[mid]["replies"][k] for k in order]})
    rep = {"moments": n, "student_matches_judge_b16": round(agree16 / max(1, n), 4)}
    for a, r in res.items():
        rep[a] = {k: round(mean(map(float, v)), 4) for k, v in r.items() if v}
    args.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    picks = PRIVATE / "analysis" / "picks"
    with (picks / f"{args.tag}_pool.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in out_pool)
    with (picks / f"{args.tag}_inputs.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out_inp)
    print(json.dumps(rep), flush=True)


def cmd_aj(args):
    """AJ's star grades: pair agreement of the student on model replies within each graded moment."""
    import lm_rm_data
    device = torch.device(args.device)
    head, saved = load_head(args.head, device)
    model, tok, _ = load_nerman(device, saved["checkpoint"])
    sessions = load_sessions()
    items = {it["id"]: it for r in lm_rm_data.ROUNDS for it in j.read_jsonl(st.round_dir(r) / "prompts.jsonl")}
    rows = [r for r in j.read_jsonl(PRIVATE / "reply_judge" / "judge17_data.jsonl")
            if r.get("src") == "aj" and r.get("kind") == "grade" and r["source"] != "real"]
    by = {}
    for r in rows:
        by.setdefault(r["moment"], []).append(r)
    agree = total = 0
    picks, rnd, bests = [], [], []
    for moment, g in by.items():
        pid = moment.split(":", 1)[1]
        if pid not in items or len(g) < 2:
            continue
        prefix, _ = moment_prefix(tok, items[pid], sessions, model.cfg.max_length)
        x = features(model, tok, prefix, [reply_tokens(tok, r["reply"])[:MAX_TOKENS] for r in g], device)
        s, _ = predict(head, x, device)
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                d = g[a]["grade"] - g[b]["grade"]
                if d:
                    total += 1
                    agree += (d > 0) == (float(s[a]) > float(s[b]))
        picks.append(g[int(s.argmax())]["grade"])
        rnd.append(mean(r["grade"] for r in g))
        bests.append(max(r["grade"] for r in g))
    rep = {"moments": len(picks), "pairs": total, "pair_agree": round(agree / max(1, total), 4),
           "stars_of_pick": round(mean(picks), 3), "stars_random": round(mean(rnd), 3), "stars_best": round(mean(bests), 3),
           "j17_5fold_reference": {"pair_agree": 0.623, "pick": 3.37, "random": 3.10, "best": 3.92}}
    args.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample")
    a.add_argument("--rounds", nargs="+", required=True)
    a.add_argument("--n", type=int, default=16)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--seed", type=int, default=1771)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--inputs", type=Path, required=True)
    a.add_argument("--shard", default="")
    a.add_argument("--int8", default="", help="mixed | split16 (lm_nerman_quant.int8_model; use --device cpu)")
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--skip", type=Path, nargs="*", default=[], help="pools whose moments are already done")
    g = sub.add_parser("merge")
    g.add_argument("--parts", type=Path, nargs="+", required=True)
    g.add_argument("--rounds", nargs="+", required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--inputs", type=Path, required=True)
    b = sub.add_parser("features")
    b.add_argument("--rounds", nargs="+", required=True)
    b.add_argument("--pools", nargs="+", required=True, help="path[=own]")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--int8", default="", help="read with the int8 copy (lm_nerman_quant.int8_model; --device cpu)")
    b.add_argument("--threads", type=int, default=2)
    b.add_argument("--limit", type=int, default=0, help="first N moments per pool (timing checks)")
    c = sub.add_parser("train")
    c.add_argument("--features", type=Path, nargs="+", required=True)
    c.add_argument("--scores", nargs="+", required=True, help="POOL_NAME=scores.jsonl")
    c.add_argument("--nerman-pool", default=None, help="pool name of Nerman's own tries (val report)")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--epochs", type=int, default=12)
    c.add_argument("--moments", type=int, default=32)
    c.add_argument("--hidden", type=int, default=512)
    c.add_argument("--dropout", type=float, default=0.1)
    c.add_argument("--lr", type=float, default=1e-3)
    c.add_argument("--wd", type=float, default=0.05)
    c.add_argument("--tau", type=float, default=0.5)
    c.add_argument("--mse", type=float, default=0.3)
    c.add_argument("--flag-weight", type=float, default=1.0)
    c.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("eval")
    d.add_argument("--rounds", nargs="+", required=True)
    d.add_argument("--head", type=Path, required=True)
    d.add_argument("--features", type=Path, nargs="+", required=True)
    d.add_argument("--pool", type=Path, required=True)
    d.add_argument("--inputs", type=Path, required=True)
    d.add_argument("--scores", type=Path, required=True)
    d.add_argument("--val-only", action="store_true")
    d.add_argument("--tag", required=True)
    d.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("aj")
    e.add_argument("--head", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    for p in (a, b, c, d, e, g):
        p.add_argument("--device", default="cuda")
        if p in (a, b):
            p.add_argument("--checkpoint", type=Path, default=NERMAN)
    args = ap.parse_args()
    {"sample": cmd_sample, "merge": cmd_merge, "features": cmd_features, "train": cmd_train, "eval": cmd_eval, "aj": cmd_aj}[args.cmd](args)


if __name__ == "__main__":
    main()
