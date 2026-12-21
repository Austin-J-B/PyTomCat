"""Best-of-N distillation for TomCatGPT (AJ 2026-11-21: "Best-of-N distillation seems good ... use BigKahuna as
the pathfinder"). The dashboard writes 8 replies and keeps the one the picker likes most; this teaches the model
to write that kind of reply first, so fewer candidates (best of 4, 2, or 1) are needed.

Round layout is lm_selftrain.py's (selftrain/<round>/prompts.jsonl + candidates*.jsonl from `lm_selftrain.py
generate`); judge grades come from `lm_reply_judge.py grade --round R` (judge_grades.json).

  gain  --round R --checkpoint C   per-token conversation gain of every candidate (lm_rerank's score, as the
                                   dashboard picker uses: log p(reply | chat) - log p(reply | header only),
                                   over reply tokens) -> gain_scores.json
  pairs --round R --picker P       DPO pairs (lm_dpo.py --pairs-file format) -> pairs_<P>.jsonl:
                                   chosen = the picker's top candidate, not one of the round's most common
                                   replies (stock replies like "yes" / "lol" are the picker's known bias);
                                   rejected = the picker's lowest candidate of similar length (within
                                   max(2, 25%) tokens, as SPIN), so the pair can't teach "shorter is better".
                                   Prompts go through the private scrubber (names -> @user; slur contexts dropped).
  report --rounds A B ...          best-of-k (k = 1, 2, 4, 8) by each picker for each round's candidates, scored by
                                   fixed scorers (the rounds' gain_scores.json and judge_grades.json): mean pick
                                   score, stock-reply share, words. Print-safe: numbers only, no member text.

Pickers: gain, judge, both (sum of the two scores, each standardized over the round).
Local research only; nothing printed here contains member text.
"""
import argparse
import collections
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_sample
import lm_selftrain as st

STOCK_TOP = 50  # this many most common candidate texts in a round count as stock replies
ECHO_MSGS = 3  # chat messages checked for copied words (echo share)


def gain(args):
    import torch
    from lm_tokenizer import Tokenizer
    out = st.round_dir(args.round)
    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    model, _ = lm_sample.load_model(Path(args.checkpoint), tokenizer, device)
    model.eval()
    limit, pad = model.cfg.max_length, tokenizer.id["<pad>"]
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    cands = st.load_candidates(out)
    rows = []  # (pid, k, ids, reply start)
    for pid, cs in cands.items():
        item = prompts[pid]
        session = {"year": item["year"], "channel": item["channel"], "msgs": item["context"]}
        opener = st.opener_tokens(item)
        full = tokenizer.session_tokens(session, tags=True)[:-1]
        first = next(i for i, t in enumerate(full) if lm_sample.is_speaker(t))
        for k, c in enumerate(cs):
            reply = c["tokens"]
            for kind, prefix in (("chat", full + opener), ("bare", full[:first] + opener)):
                prefix = lm_sample.fit(prefix, limit - len(reply))
                ids = [tokenizer.id[t] for t in prefix + reply]
                rows.append((pid, k, kind, ids[:limit], len(prefix)))
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][3]))
    logp = [0.0] * len(rows)
    if device.type == "cuda":  # fail with an error instead of spilling into system RAM (Windows sysmem fallback
        torch.cuda.set_per_process_memory_fraction(0.8)  # took 22 GB of RAM on 2026-11-22 with free widths)
    with torch.inference_mode():
        for at in range(0, len(order), args.batch_size):
            group = order[at:at + args.batch_size]
            width = -(-max(len(rows[i][3]) for i in group) // 32) * 32  # few distinct shapes: cache stays small
            ids = torch.full((len(group), width), pad, dtype=torch.long)
            for r, i in enumerate(group):
                ids[r, :len(rows[i][3])] = torch.tensor(rows[i][3])
            ids = ids.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(ids[:, :-1])
            lp = logits.float().log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
            for r, i in enumerate(group):
                start, end = rows[i][4], len(rows[i][3])
                logp[i] = float(lp[r, start - 1:end - 1].sum())
    by = collections.defaultdict(dict)
    for (pid, k, kind, ids, start), v in zip(rows, logp):
        by[(pid, k)][kind] = (v, len(ids) - start)
    result = {pid: [None] * len(cs) for pid, cs in cands.items()}
    for (pid, k), d in by.items():
        result[pid][k] = round((d["chat"][0] - d["bare"][0]) / d["chat"][1], 5)
    (out / "gain_scores.json").write_text(json.dumps({"checkpoint": str(args.checkpoint), "gain": result}) + "\n",
                                          encoding="utf-8")
    flat = [x for v in result.values() for x in v]
    print(json.dumps({"round": args.round, "replies": len(flat), "mean_gain": round(statistics.mean(flat), 4)}))


def load_scores(out):
    """{pid: {"gain": [...], "judge": [...]}} for whatever score files the round has."""
    scores = collections.defaultdict(dict)
    if (out / "gain_scores.json").exists():
        for pid, v in json.loads((out / "gain_scores.json").read_text(encoding="utf-8"))["gain"].items():
            scores[pid]["gain"] = v
    if (out / "judge_grades.json").exists():
        for pid, v in json.loads((out / "judge_grades.json").read_text(encoding="utf-8"))["grades"].items():
            scores[pid]["judge"] = v["candidates"]
    return scores


def standardize(scores, key):
    flat = [x for s in scores.values() if key in s for x in s[key]]
    mu, sd = statistics.mean(flat), statistics.pstdev(flat) or 1.0
    return lambda x: (x - mu) / sd


def echo_shares(prompts, cands):
    """{pid: [share of each candidate's content words that appear in the last ECHO_MSGS chat messages]}.
    The gain loves echoes: the first pilot (2026-11-22) trained on gain picks reused 37% of its words from the
    last 3 messages, vs 16% for BigKahuna and 12% for real member replies."""
    from lm_watch import content_words
    out = {}
    for pid, cs in cands.items():
        recent = {w for m in prompts[pid]["context"][-ECHO_MSGS:] for w in content_words(m.get("text") or "")}
        out[pid] = [(sum(w in recent for w in ws) / len(ws)) if (ws := content_words(c["text"])) else 0.0 for c in cs]
    return out


def picker_scores(scores, picker, echo=None, penalty=0.0):
    """{pid: [score per candidate]} for one picker. With penalty, gain becomes gain - penalty * echo share."""
    if penalty:
        scores = {pid: {**s, "gain": [g - penalty * e for g, e in zip(s["gain"], echo[pid])]} if "gain" in s else s
                  for pid, s in scores.items()}
    if picker in ("gain", "judge"):
        return {pid: s[picker] for pid, s in scores.items() if picker in s}
    zg, zj = standardize(scores, "gain"), standardize(scores, "judge")
    return {pid: [zg(a) + zj(b) for a, b in zip(s["gain"], s["judge"])]
            for pid, s in scores.items() if "gain" in s and "judge" in s}


def stock_texts(cands):
    counts = collections.Counter()
    for cs in cands.values():
        for c in cs:
            counts[c["text"].strip().lower()] += c.get("count", 1)
    return {t for t, _ in counts.most_common(STOCK_TOP)}


def pairs(args):
    from lm_heavyfacts_retrain import Scrubber
    from lm_spin_pairs import PLACEHOLDER, clean_prompt, close
    out = st.round_dir(args.round)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    cands = st.load_candidates(out)
    pick = picker_scores(load_scores(out), args.picker, echo_shares(prompts, cands), args.echo_penalty)
    stock, scrub, counts, rows = stock_texts(cands), Scrubber(), collections.Counter(), []
    for pid, cs in cands.items():
        if pid not in pick:
            counts["no_scores"] += 1
            continue
        prompt = clean_prompt(scrub, prompts[pid])
        if prompt is None:
            counts["slur_context"] += 1
            continue
        ok = [(s, c) for s, c in zip(pick[pid], cs)
              if c["text"].strip() and not PLACEHOLDER.search(c["text"]) and not lm_sample.is_unsendable(c["text"])]
        top = [(s, c) for s, c in ok if c["text"].strip().lower() not in stock]
        if len(ok) < 2 or not top:
            counts["too_few"] += 1
            continue
        s_best, best = max(top, key=lambda x: x[0])
        worse = [(s, c) for s, c in ok if c is not best and close(len(best["tokens"]), len(c["tokens"]))
                 and s < s_best - args.margin]
        if not worse:
            counts["no_close_worse"] += 1
            continue
        s_worst, worst = min(worse, key=lambda x: x[0])
        counts["pairs"] += 1
        counts["chosen_was_overall_top"] += s_best == max(s for s, _ in ok)
        rows.append({"prompt": prompt, "chosen": best["tokens"], "rejected": worst["tokens"], "weight": 1.0,
                     "kind": f"bon_{args.picker}", "gap": round(s_best - s_worst, 4)})
    path = out / f"pairs_{args.picker}{f'_echo{args.echo_penalty:g}' if args.echo_penalty else ''}.jsonl"
    st.write_jsonl(path, rows)
    gaps = [r["gap"] for r in rows]
    print(json.dumps({"round": args.round, "picker": args.picker, **counts,
                      "median_gap": round(statistics.median(gaps), 3) if gaps else None,
                      "mean_len_chosen": round(statistics.mean(len(r["chosen"]) for r in rows), 2),
                      "mean_len_rejected": round(statistics.mean(len(r["rejected"]) for r in rows), 2)}))
    print(f"wrote {path}")


def report(args):
    """Best-of-k by each picker, judged by fixed scorers. Each round's candidates are expanded by their sample
    counts (so duplicates weigh as often as they were sampled) and k-subsets are drawn at random."""
    rng, table = random.Random(args.seed), []
    for name in args.rounds:
        out = st.round_dir(name)
        cands = st.load_candidates(out)
        scores = load_scores(out)
        echo = echo_shares({p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}, cands)
        stock = stock_texts(st.load_candidates(st.round_dir(args.stock_round))) if args.stock_round else stock_texts(cands)
        pickers = {p: picker_scores(scores, p) for p in ("gain", "judge", "both")}
        pickers.update({f"{p}_echo{args.echo_penalty:g}": picker_scores(scores, p, echo, args.echo_penalty)
                        for p in ("gain", "both") if args.echo_penalty})
        for k in args.k:
            for picker, pick in pickers.items():
                got = collections.defaultdict(list)
                for pid, cs in cands.items():
                    if pid not in pick or "gain" not in scores[pid] or "judge" not in scores[pid]:
                        continue
                    pool = [i for i, c in enumerate(cs) for _ in range(c.get("count", 1))]
                    for _ in range(args.draws):
                        chosen = rng.sample(pool, min(k, len(pool)))
                        i = max(chosen, key=lambda i: pick[pid][i])
                        got["gain"].append(scores[pid]["gain"][i])
                        got["judge"].append(scores[pid]["judge"][i])
                        got["stock"].append(cs[i]["text"].strip().lower() in stock)
                        got["words"].append(len(cs[i]["text"].split()))
                        got["echo"].append(echo[pid][i])
                if got:
                    table.append({"round": name, "k": k, "picker": picker,
                                  **{m: round(statistics.mean(v), 4) for m, v in got.items()}})
    for row in table:
        print(json.dumps(row))
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gain")
    g.add_argument("--round", required=True)
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--device", default="cuda")
    p = sub.add_parser("pairs")
    p.add_argument("--round", required=True)
    p.add_argument("--picker", choices=("gain", "judge", "both"), default="both")
    p.add_argument("--margin", type=float, default=0.0, help="minimum picker-score gap between chosen and rejected")
    p.add_argument("--echo-penalty", type=float, default=0.0, help="gain minus this times the echo share")
    r = sub.add_parser("report")
    r.add_argument("--rounds", nargs="+", required=True)
    r.add_argument("--k", type=int, nargs="+", default=[1, 2, 4, 8])
    r.add_argument("--draws", type=int, default=20)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--stock-round", help="take the stock-reply list from this round (same list for every model)")
    r.add_argument("--echo-penalty", type=float, default=0.0, help="also report gain/both pickers with this penalty")
    r.add_argument("--out")
    args = ap.parse_args()
    {"gain": gain, "pairs": pairs, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
