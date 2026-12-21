"""Free local best-of-N: pick one of a round's sampled replies per prompt, no LLM calls.

The reply judge (lm_reply_judge.py) only works when it compares replies of similar
length (alone it picks "yes" 83% of the time). So each prompt first draws a length
bucket from the real members' mix, then the judge picks within that bucket.

  pick   --round R  -> R/picks.jsonl   (every prompt's pick, with its judge score)
                       R/train.jsonl   (picks with judge score >= --min-judge, selftrain format)
On a round that also has LLM grades (grades.json) it prints how good the picks are.
"""
import argparse, collections, json, random, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j, lm_selftrain as st, lm_reply_judge as rj, lm_sample
from lm_tokenizer import Tokenizer

JUDGE = j.PRIVATE / "reply_judge" / "judge_r1.pt"
# Real member replies on the judge prompts: 11% are <=2 words, 28% are 3-5, 61% are 6+.
MIX = [("short", 0.11, lambda w: w <= 2), ("mid", 0.28, lambda w: 3 <= w <= 5), ("long", 0.61, lambda w: w >= 6)]


def bucket_pick(cands, rng):
    """Draw a length bucket from the real mix; fall back to the nearest bucket with candidates."""
    r, acc, drawn = rng.random(), 0.0, len(MIX) - 1
    for k, (_, share, _) in enumerate(MIX):
        acc += share
        if r < acc:
            drawn = k
            break
    for k in sorted(range(len(MIX)), key=lambda k: abs(k - drawn)):
        inside = [i for i, c in enumerate(cands) if MIX[k][2](len(c["text"].split()))]
        if inside:
            return MIX[k][0], inside
    return None, []


def pick(args):
    out = st.round_dir(args.round)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    cands = st.load_candidates(out)
    tok = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    dev = torch.device(args.device)
    judge = rj.load_judge(Path(args.judge), tok, dev)
    model, _ = lm_sample.load_model(st.PROTOTYPE, tok, dev)
    limit = model.cfg.max_length
    del model
    ex, meta = [], []
    for pid, cs in cands.items():
        for k, c in enumerate(cs):
            ids, s, e = rj.encode(tok, prompts[pid], c["tokens"], limit)
            ex.append({"ids": ids, "start": s, "end": e, "item": prompts[pid], "reply": c["tokens"]})
            meta.append((pid, k))
    scores = rj.predict(judge, ex, dev, tok.id["<pad>"], size=args.batch_size)
    by = collections.defaultdict(dict)
    for (pid, k), x in zip(meta, scores):
        by[pid][k] = x
    rng = random.Random(args.seed)
    grades = json.loads((out / "grades.json").read_text(encoding="utf-8")) if (out / "grades.json").exists() else {}
    picks, kept = [], []
    for pid in sorted(cands):
        cs = cands[pid]
        name, inside = bucket_pick(cs, rng)
        if not inside:
            continue
        k = max(inside, key=lambda i: by[pid][i])
        row = {"id": pid, "bucket": name, "k": k, "judge": by[pid][k], "text": cs[k]["text"]}
        g = grades.get(pid)
        if g and all(p in g for p in st.PASSES) and len(g["gemini_a"]["candidates"]) == len(cs):
            row["llm"] = sum(g[p]["candidates"][k] for p in st.PASSES) / 3
        picks.append(row)
        if row["judge"] >= args.min_judge:
            item = prompts[pid]
            kept.append({**{key: item[key] for key in ("id", "channel", "year", "context", "speaker", "re")},
                         "text": cs[k]["text"], "tokens": cs[k]["tokens"], "count": cs[k]["count"],
                         "judge": row["judge"], "weight": args.weight})
    st.write_jsonl(out / "picks.jsonl", picks)
    st.write_jsonl(out / "train.jsonl" if not grades else out / "train_bestof.jsonl", kept)
    print(f"{len(picks)} prompts picked, {len(kept)} kept at judge >= {args.min_judge}"
          f" ({collections.Counter(p['bucket'] for p in picks)})")
    graded = [p for p in picks if "llm" in p]
    if graded:
        graded.sort(key=lambda p: p["judge"])
        print(f"LLM-graded picks: mean {sum(p['llm'] for p in graded) / len(graded):.2f}")
        for q in range(5):
            part = graded[q * len(graded) // 5:(q + 1) * len(graded) // 5]
            print(f"  judge quintile {q + 1} (>= {part[0]['judge']:.2f}): LLM mean"
                  f" {sum(p['llm'] for p in part) / len(part):.2f}, graded good"
                  f" {sum(p['llm'] >= 2.5 for p in part) / len(part):.0%}")
        above = [p for p in graded if p["judge"] >= args.min_judge]
        if above:
            print(f"  kept at >= {args.min_judge}: {len(above)} picks, LLM mean"
                  f" {sum(p['llm'] for p in above) / len(above):.2f}")
    for p in rng.sample(picks, min(8, len(picks))):
        llm = f" LLM {p['llm']:.2f}" if "llm" in p else ""
        print(f"  [{p['bucket']:5s} judge {p['judge']:.2f}{llm}] {j.one_line(p['text'])[:110]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--round", required=True)
    p.add_argument("--judge", default=str(JUDGE))
    p.add_argument("--min-judge", type=float, default=2.0)
    p.add_argument("--weight", type=float, default=0.4, help="selftrain row weight for each kept pick")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default="cuda")
    args = ap.parse_args()
    {"pick": pick}[args.cmd](args)


if __name__ == "__main__":
    main()
