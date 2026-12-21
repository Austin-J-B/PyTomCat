"""Turn a self-train round's 16 samples per prompt into judged better/worse pairs for lm_dpo.py.

  score --round R [--shard i/n]  -> R/judged{.si}.jsonl  (judge v1 score + self score per sample)
  pairs --round R                -> R/pairs.jsonl        (lm_dpo.py --pairs-file rows)

The ranking is judge v1 (trained on AJ's gold grades; lm_gold_judge.py) plus the chat model's
own score (mean log p + PMI), combined by rank. On the 100 gold prompts that combined
best-vs-worst pair was graded the right way round 47 times, wrong 13, same grade 40.

Per prompt: chosen = the top-ranked sample; rejected = the lowest-ranked sample of similar
length (within max(2, 25%) tokens), so the pair can't teach "shorter is better" or the reverse.
A second pair comes from the second-ranked sample when it has its own length-matched loser.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_gold_judge as gj
import lm_selftrain as st


def score(args):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch
    import lm_gold_prepare as gp
    import lm_reply_judge as rj
    torch.set_num_threads(args.threads)
    out = st.round_dir(args.round)
    judge = json.loads((gj.OUT / "judge.json").read_text(encoding="utf-8"))
    names = judge["features"]
    mu, sd, w = np.array(judge["mean"]), np.array(judge["std"]), np.array(judge["weights"])
    sampler = gp.Sampler(Path(args.model), j.CORPUS / "tokenizer_6000.json", args.threads)
    tok = sampler.tok
    old = {n: rj.load_judge(j.PRIVATE / "reply_judge" / f"{n}.pt", tok, sampler.device)
           for n in gj.OLD_JUDGES if n in names}
    prompts = j.read_jsonl(out / "prompts.jsonl")
    cands = st.load_candidates(out)
    part, parts = (int(x) for x in args.shard.split("/"))
    todo = [p for p in prompts if p["id"] in cands][part::parts]
    path = out / (f"judged.s{part}.jsonl" if parts > 1 else "judged.jsonl")
    done = {r["id"] for r in j.read_jsonl(path)} if path.exists() else set()
    with path.open("a", encoding="utf-8") as fh:
        for n, p in enumerate(todo, 1):
            if p["id"] in done or not cands[p["id"]]:
                continue
            cs = cands[p["id"]]
            item = sampler.fits(dict(p)) or dict(p)
            replies = [c["tokens"][:gp.MAX_TOKENS] for c in cs]
            samples = [{"tokens": r} for r in replies]
            sampler.score(item, samples)
            olds = {}
            for name, model in old.items():
                ex = []
                for r in replies:
                    ids, s, e = rj.encode(tok, item, r, sampler.limit)
                    ex.append({"ids": ids, "start": s, "end": e, "item": item, "reply": r})
                olds[name] = rj.predict(model, ex, sampler.device, tok.id["<pad>"], size=32)
            gp_item = {**p, "is_question": gp.is_question(p["context"][p["parent"]]["text"])}
            rows = []
            for k, (c, s) in enumerate(zip(cs, samples)):
                sc = s["scores"]
                f = {"mean_logp": sc["mean_logp"], "pmi": sc["pmi"], "sum_logp": sc["mean_logp"] * sc["tokens"] / 10,
                     "sum_pmi": sc["pmi"] * sc["tokens"] / 10, "log_tokens": math.log(sc["tokens"])}
                f.update(gj.surface(c["text"], gp_item))
                f.update({name: float(v[k]) for name, v in olds.items()})
                x = (np.array([f[k2] for k2 in names]) - mu) / sd
                rows.append({"k": k, "judge": float(x @ w + judge["bias"]), "self": sc["mean_logp"] + sc["pmi"],
                             "tokens": len(c["tokens"])})
            fh.write(json.dumps({"id": p["id"], "scores": rows}) + "\n")
            fh.flush()
            if n % 50 == 0:
                print(f"{n}/{len(todo)} prompts", flush=True)
    print(f"done -> {path}")


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0] * len(values)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def close(a, b):
    return abs(a - b) <= max(2, 0.25 * a)


def pairs(args):
    out = st.round_dir(args.round)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    cands = st.load_candidates(out)
    judged = [r for path in sorted(out.glob("judged*.jsonl")) for r in j.read_jsonl(path)]
    rows, skipped, uses = [], 0, {}
    for r in judged:
        cs, sc = cands[r["id"]], r["scores"]
        if len(sc) < 4:
            skipped += 1
            continue
        jr, sr = ranks([s["judge"] for s in sc]), ranks([s["self"] for s in sc])
        # Judge only by default: adding the self score made winners stock phrases 20% of the
        # time vs 8% for losers (it rewards likely, generic replies); judge alone is 13% vs 14%.
        combined = [jr[i] + sr[i] if args.rank == "both" else 2 * jr[i] for i in range(len(sc))]
        # A chosen reply text may win at most --max-same times across the round ("yes" won 44).
        for i in range(len(sc)):
            if uses.get(" ".join(cs[sc[i]["k"]]["text"].lower().split()), 0) >= args.max_same:
                combined[i] = -1
        order = sorted(range(len(sc)), key=lambda i: -combined[i])
        used = set()
        for top in order[:2]:
            if top in used or combined[top] < 0:
                continue
            losers = [i for i in reversed(order) if i not in used and i != top
                      and close(sc[top]["tokens"], sc[i]["tokens"]) and combined[top] - combined[i] >= args.margin]
            if not losers:
                continue
            bot = losers[0]
            used |= {top, bot}
            key = " ".join(cs[sc[top]["k"]]["text"].lower().split())
            uses[key] = uses.get(key, 0) + 1
            rows.append({"prompt": prompts[r["id"]], "chosen": cs[sc[top]["k"]]["tokens"],
                         "rejected": cs[sc[bot]["k"]]["tokens"], "weight": 1.0,
                         "chosen_text": cs[sc[top]["k"]]["text"], "rejected_text": cs[sc[bot]["k"]]["text"]})
    st.write_jsonl(out / "pairs.jsonl", rows)
    words = [len(r["chosen_text"].split()) for r in rows]
    print(f"{len(rows)} pairs from {len(judged)} prompts ({skipped} skipped); chosen words: "
          f"<=2 {sum(w <= 2 for w in words) / len(words):.0%}, 3-5 {sum(3 <= w <= 5 for w in words) / len(words):.0%},"
          f" 6+ {sum(w >= 6 for w in words) / len(words):.0%}")
    for r in rows[:: max(1, len(rows) // 10)][:10]:
        print(f"  + {r['chosen_text'][:90]}\n  - {r['rejected_text'][:90]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--model", default=str(j.PRIVATE / "experiments/preference_followup_candidate/model.pt"))
    s.add_argument("--threads", type=int, default=3)
    s.add_argument("--shard", default="0/1")
    p = sub.add_parser("pairs")
    p.add_argument("--margin", type=int, default=8, help="minimum combined-rank gap (0-30) between the two sides")
    p.add_argument("--rank", choices=("judge", "both"), default="judge")
    p.add_argument("--max-same", type=int, default=5)
    args = ap.parse_args()
    {"score": score, "pairs": pairs}[args.cmd](args)


if __name__ == "__main__":
    main()
