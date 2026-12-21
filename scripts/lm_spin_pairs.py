"""Real-vs-own-sample pairs (SPIN) plus AJ's graded pairs, in lm_dpo.py --pairs-file format.

SPIN ("self-play fine-tuning"): for each chat moment the better side is what the member really
replied and the worse side is one of the model's own samples for the same moment, picked to be
of similar length (within max(2, 25%) tokens) so the pair can't teach "longer is better" or
the reverse. In AJ's gold grading the real reply was Good 69% of the time vs 16-20% for samples.

Real replies and contexts go through the private blocklist (lm_heavyfacts_retrain.Scrubber):
member names become "@user", and a moment is skipped when its reply is unsendable, a photo or
link placeholder, or any context message has a slur.

AJ's gold grades add every better-graded vs worse-graded pair for the same prompt (Good > Meh,
Good > Bad, Meh > Bad), weighted --gold-weight. The locked eval prompts and every prompt shown
on an A/B check page are held out, so later A/B checks stay clean.

  prompts --round R --count N   -> R/prompts.jsonl (up to 3 reply moments per conversation, train split,
                                   held-out sessions excluded; then lm_selftrain.py generate)
  style-prompts --round R --count N
                                -> R/prompts.jsonl from lm_style_corpus.py's rows instead: the real side is a
                                   message by one of the four group-chat people (server or group chat, train
                                   days only), whether or not it used Discord's reply button
  pairs --round R               -> R/pairs.jsonl (--gold-weight 0: no graded pairs, e.g. for Stray, whose
                                   gold grades were of other models' replies)

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_spin_pairs.py --round spin1 pairs
"""
import argparse
import collections
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_sample
import lm_selftrain as st
from lm_heavyfacts_retrain import Scrubber
from lm_reply_judge import reply_tokens
from lm_tokenizer import Tokenizer

GOLD = j.PRIVATE / "gold_review" / "labels.sqlite3"
AB_DIR = j.PRIVATE / "ab_check"
PLACEHOLDER = re.compile(r"\[(image|photo|video|gif|link|sticker|file|attachment|audio)[^\]]*\]|https?://", re.I)
RANK = {"good": 2, "meh": 1, "bad": 0}


def close(a, b):
    return abs(a - b) <= max(2, 0.25 * a)


def read_only(path):
    return sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)


def held_out_ids():
    ids = set()
    with read_only(GOLD) as c:
        ids |= {r[0] for r in c.execute("select prompt_id from prompts where locked_eval=1")}
    for db in AB_DIR.glob("*.sqlite3"):
        with read_only(db) as c:
            ids |= {r[0] for r in c.execute("select prompt_id from cards")}
    return ids


def clean_prompt(scrub, p):
    """Scrubbed copy of a prompt, or None if a context message has a slur."""
    ctx = []
    for m in p["context"]:
        if scrub.slurs.search(m["text"]):
            return None
        ctx.append({**m, "text": scrub.text(m["text"])})
    return {**p, "context": ctx}


def spin_pairs(round_name, tok, scrub, skip, counts):
    out = st.round_dir(round_name)
    cands = st.load_candidates(out)
    rows = []
    for p in j.read_jsonl(out / "prompts.jsonl"):
        if p["id"] in skip or p["id"] not in cands:
            counts["spin_held_out_or_missing"] += 1
            continue
        real = scrub.text(p["real"].strip())
        if not real or PLACEHOLDER.search(real) or lm_sample.is_unsendable(real):
            counts["spin_bad_real"] += 1
            continue
        prompt = clean_prompt(scrub, p)
        if prompt is None:
            counts["spin_slur_context"] += 1
            continue
        chosen = reply_tokens(tok, prompt, real)
        options = [c for c in cands[p["id"]] if c["text"].strip().lower() != real.lower()
                   and not lm_sample.is_unsendable(c["text"]) and close(len(chosen), len(c["tokens"]))]
        if not options:
            counts["spin_no_length_match"] += 1
            continue
        bad = min(options, key=lambda c: abs(len(c["tokens"]) - len(chosen)))
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": bad["tokens"], "weight": 1.0,
                     "chosen_text": real, "rejected_text": bad["text"], "source": "spin"})
    counts["spin_pairs"] = len(rows)
    return rows


def gold_pairs(tok, scrub, skip, weight, counts):
    q = """select p.prompt_id, p.year, p.channel, p.context_json, p.parent, p.speaker, p.re, c.text, g.grade
           from candidates c join prompts p using (prompt_id)
           join grades g on g.grade_id = (select max(grade_id) from grades where candidate_id = c.candidate_id)
           where p.locked_eval = 0"""
    by = collections.defaultdict(list)
    with read_only(GOLD) as c:
        for pid, year, channel, ctx, parent, speaker, re_, text, grade in c.execute(q):
            if pid in skip:
                counts["gold_held_out_candidates"] += 1
                continue
            p = {"id": pid, "year": year, "channel": channel, "context": json.loads(ctx), "parent": parent,
                 "speaker": speaker, "re": re_}
            by[pid].append((p, scrub.text(text.strip()), grade))
    rows = []
    for pid, cs in by.items():
        prompt = clean_prompt(scrub, cs[0][0])
        if prompt is None:
            continue
        ok = [(t, g) for _, t, g in cs if t and not PLACEHOLDER.search(t) and not lm_sample.is_unsendable(t)]
        for a, ga in ok:
            for b, gb in ok:
                if RANK[ga] > RANK[gb]:
                    rows.append({"prompt": prompt, "chosen": reply_tokens(tok, prompt, a),
                                 "rejected": reply_tokens(tok, prompt, b), "weight": weight,
                                 "chosen_text": a, "rejected_text": b, "source": "gold"})
    counts["gold_prompts"] = len(by)
    counts["gold_pairs"] = len(rows)
    return rows


def make_prompts(args):
    """Every usable reply moment (j.candidates' rules), up to --per-session per conversation."""
    skip = {i.rsplit(":", 1)[0] for i in held_out_ids()}
    skip |= {it["id"].rsplit(":", 1)[0] for it in j.read_jsonl(j.JUDGE / "items.jsonl")}
    rng, pool = random.Random(args.seed), []
    for session in j.read_jsonl(j.CORPUS / "sessions.jsonl"):
        if session.get("split") != "train" or "bot" in session["channel"] or session["id"] in skip:
            continue
        msgs, events = session["msgs"], []
        for i, m in enumerate(msgs):
            target = m.get("re")
            if not i or not target or target == m["s"] or j.unsuitable(m["text"]) or len(j.WORDS.findall(m["text"])) < 2:
                continue
            window = msgs[max(0, i - j.CONTEXT):i]
            parent = next((k for k in range(len(window) - 1, -1, -1) if window[k]["s"] == target), None)
            if parent is None or len(j.WORDS.findall(window[parent]["text"])) < 3 or j.unsuitable(window[parent]["text"]):
                continue
            events.append((i, parent, window))
        for i, parent, window in rng.sample(events, min(args.per_session, len(events))):
            m = msgs[i]
            pool.append({"id": f"{session['id']}:{i}", "channel": session["channel"], "year": session["year"],
                         "context": [{k: v for k, v in x.items() if k in ("s", "text", "re", "img", "photo")} for x in window],
                         "parent": parent, "speaker": m["s"], "re": m["re"], "real": m["text"]})
    rng.shuffle(pool)
    cap, per_channel, items = int(args.count * args.channel_cap), collections.Counter(), []
    for it in pool:
        if len(items) < args.count and per_channel[it["channel"]] < cap and not st.photo_parent(it):
            per_channel[it["channel"]] += 1
            items.append(it)
    out = st.round_dir(args.round)
    out.mkdir(parents=True, exist_ok=True)
    st.write_jsonl(out / "prompts.jsonl", items)
    print(f"{len(items)} prompts from {len(pool)} moments; {per_channel.most_common(6)}")


def make_style_prompts(args):
    """SPIN prompts from style_rows.jsonl (already train-only, held-out sessions and bot channels skipped)."""
    tok = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    skip = {i.rsplit(":", 1)[0] for i in held_out_ids()}
    rows = [r for r in j.read_jsonl(args.rows) if not {"<photo>", "<img>"} & set(r["tokens"])]
    rng, items = random.Random(args.seed), []
    rng.shuffle(rows)
    for r in rows:
        if len(items) >= args.count:
            break
        real = tok.decode(r["tokens"][:-1]).strip()
        if not real or len(j.WORDS.findall(real)) < 2 or r["source"] in skip:
            continue
        ctx = r["context"]
        parent = next((k for k in range(len(ctx) - 1, -1, -1) if ctx[k]["s"] == r["re"]), len(ctx) - 1)
        items.append({"id": f"style:{r['source']}", "channel": r["channel"], "year": r["year"], "context": ctx,
                      "parent": parent, "speaker": r["speaker"], "re": r["re"], "real": real})
    out = st.round_dir(args.round)
    out.mkdir(parents=True, exist_ok=True)
    st.write_jsonl(out / "prompts.jsonl", items)
    group = sum(i["id"].startswith("style:group") for i in items)
    print(f"{len(items)} prompts from {len(rows)} style rows; {group} from the group chat,"
          f" {sum(bool(i['re']) for i in items)} Discord replies")


def make_pairs(args):
    tok = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    scrub, counts = Scrubber(), collections.Counter()
    skip = held_out_ids()
    rows = spin_pairs(args.round, tok, scrub, skip, counts)
    if args.gold_weight:
        rows += gold_pairs(tok, scrub, skip, args.gold_weight, counts)
    out = st.round_dir(args.round) / "pairs.jsonl"
    st.write_jsonl(out, rows)
    counts["held_out_prompt_ids"] = len(skip)
    counts["names_replaced"] = scrub.counts["names_replaced"]
    print(json.dumps(dict(counts)))
    spin = [r for r in rows if r["source"] == "spin"]
    gap = [len(r["chosen"]) - len(r["rejected"]) for r in spin]
    if gap:
        print(f"spin length gap (chosen - rejected tokens): mean {sum(gap) / len(gap):+.2f},"
              f" chosen longer {sum(g > 0 for g in gap)}, shorter {sum(g < 0 for g in gap)}, equal {sum(g == 0 for g in gap)}")
    for r in spin[:: max(1, len(spin) // 8)][:8]:
        print(f"  + {j.one_line(r['chosen_text'])[:90]}\n  - {j.one_line(r['rejected_text'])[:90]}")
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--count", type=int, default=10000)
    p.add_argument("--per-session", type=int, default=3)
    p.add_argument("--channel-cap", type=float, default=0.45)
    p.add_argument("--seed", type=int, default=1120)
    sp = sub.add_parser("style-prompts")
    sp.add_argument("--count", type=int, default=10000)
    sp.add_argument("--rows", type=Path, default=j.PRIVATE / "style" / "style_rows.jsonl")
    sp.add_argument("--seed", type=int, default=1121)
    q = sub.add_parser("pairs")
    q.add_argument("--gold-weight", type=float, default=1.5)
    args = ap.parse_args()
    {"prompts": make_prompts, "style-prompts": make_style_prompts, "pairs": make_pairs}[args.cmd](args)


if __name__ == "__main__":
    main()
