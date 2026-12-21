"""Data for the CCC stage and the final style stage (AJ, Derek, Kaz and Izzy), 2026-11-19.

AJ wants the bot to talk like the four people in their private group chat. They also wrote about a
third of the server's member messages, so the style stage uses both:

  ccc     the scrubbed server corpus (stage_g/refine_heavyfacts_A_20261119/corpus: names -> @user,
          slur messages dropped) with each session's split reset to corpus_v2's, so validation loss
          and held-out sessions line up with g0's lineage. -> style/ccc_corpus/
  group   AJ's DiscordChatExporter JSON of the group chat (cache/tomcat_lm/group_chat/*.json) ->
          sessions with the server corpus's rules (lm_build_corpus: 30-minute gaps, day breaks,
          speaker slots, reply links, the same cleaning), then the same blocklist scrub. Only the
          four people's Default/Reply messages; system messages (member added, renamed, ...) are
          skipped. Val = calendar days with sha256(day) % 10 == 0. -> style/group_sessions.jsonl
  rows    reply-only training rows (lm_train.py --selftrain format): the conversation so far is
          context (everyone's messages), and the target is one message written by one of the four.
          Server rows come from train-split sessions only, minus every gold-review, A/B-card and
          judge-item session; group rows from group train days, weighted --group-weight.
          -> style/style_rows.jsonl

The four are identified by Discord user ID from the group chat export (its posting authors).
IDs and names are never printed or written outside git-ignored cache/.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_style_corpus.py ccc
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_style_corpus.py group
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_style_corpus.py rows
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_selftrain as st
from lm_build_corpus import CENTRAL, EMOJIS, SESSION_GAP_S, clean, session_slots
from lm_heavyfacts_retrain import Scrubber
from lm_reply_judge import reply_tokens
from lm_spin_pairs import held_out_ids
from lm_tokenizer import Tokenizer
from lm_train import is_bot_command, placeholder_only

SCRUBBED = j.PRIVATE / "sweeps" / "stage_g" / "refine_heavyfacts_A_20261119" / "corpus"
GROUP_EXPORTS = j.PRIVATE / "group_chat"
EXPORT = j.PRIVATE / "discord_export" / "channels"
OUT = j.PRIVATE / "style"
CCC = OUT / "ccc_corpus"
GROUP = OUT / "group_sessions.jsonl"
ROWS = OUT / "style_rows.jsonl"
TOKENIZER = j.CORPUS / "tokenizer_6000.json"


def group_export():
    files = sorted(GROUP_EXPORTS.glob("*.json"))
    if len(files) != 1:
        raise SystemExit(f"expected one export in {GROUP_EXPORTS}, found {len(files)}")
    return json.loads(files[0].read_text(encoding="utf-8"))


def the_four(export):
    posts = collections.Counter(m["author"]["id"] for m in export["messages"]
                                if m["type"] in ("Default", "Reply") and not m["author"].get("isBot"))
    four = {a for a, n in posts.items() if n >= 100}
    if len(four) != 4:
        raise SystemExit(f"expected 4 regular posters in the group chat, found {len(four)}")
    return four


def make_ccc(args):
    splits = {r["id"]: r["split"] for r in j.read_jsonl(j.CORPUS / "sessions.jsonl")}
    CCC.mkdir(parents=True, exist_ok=True)
    counts = collections.Counter()
    with (CCC / "sessions.jsonl").open("w", encoding="utf-8") as out:
        for s in j.read_jsonl(SCRUBBED / "sessions.jsonl"):
            split = splits.get(s["id"])
            if split is None:
                counts["not_in_corpus_v2"] += 1
                continue
            counts[f"{s['split']}->{split}"] += 1
            out.write(json.dumps({**s, "split": split}, ensure_ascii=False) + "\n")
    for name in ("cat_lines_train.jsonl", "cat_quiz.jsonl"):
        shutil.copyfile(SCRUBBED / name, CCC / name)
    print(json.dumps(dict(counts)))


def make_group(args):
    export = group_export()
    four = the_four(export)
    server_emoji = {e["id"] for e in json.loads(EMOJIS.read_text(encoding="utf-8"))}
    scrub, removed, counts = Scrubber(), collections.Counter(), collections.Counter()
    rows = []
    for m in export["messages"]:
        if m["type"] not in ("Default", "Reply"):
            counts["system_message"] += 1
            continue
        if m["author"]["id"] not in four:
            counts["not_the_four"] += 1
            continue
        raw = m.get("content") or ""
        if "```" in raw or len(raw) > 700:
            counts["code_or_long"] += 1
            continue
        if scrub.slurs.search(raw):
            counts["slur"] += 1
            continue
        text = clean(scrub.text(raw), server_emoji, removed)
        if not text and not m.get("attachments"):
            counts["empty"] += 1
            continue
        ref = (m.get("reference") or {}).get("messageId") if m["type"] == "Reply" else None
        rows.append({"id": m["id"], "author": m["author"]["id"], "reply": ref, "text": text,
                     "img": bool(m.get("attachments")), "ts": dt.datetime.fromisoformat(m["timestamp"])})
    rows.sort(key=lambda r: int(r["id"]))
    sessions, current, prev = [], [], None
    for r in rows:
        if prev and prev["author"] == r["author"] and prev["text"] == r["text"] and r["text"]:
            counts["repeated_back_to_back"] += 1
            continue
        if prev and ((r["ts"] - prev["ts"]).total_seconds() > SESSION_GAP_S
                     or r["ts"].astimezone(CENTRAL).date() != prev["ts"].astimezone(CENTRAL).date()):
            sessions.append(current)
            current = []
        current.append(r)
        prev = r
    if current:
        sessions.append(current)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    with GROUP.open("w", encoding="utf-8") as fh:
        for sess in sessions:
            placed = session_slots([(r["id"], r["author"], r["reply"]) for r in sess], "wrap")
            msgs = []
            for r, (s, target) in zip(sess, placed):
                msg = {"s": s, "text": r["text"]}
                if target is not None:
                    msg["re"] = target
                if r["img"]:
                    msg["img"] = True
                msgs.append(msg)
            day = sess[0]["ts"].astimezone(CENTRAL).date().isoformat()
            split = "val" if int(hashlib.sha256(day.encode()).hexdigest(), 16) % 10 == 0 else "train"
            fh.write(json.dumps({"id": f"group_{sess[0]['id']}", "split": split, "channel": "group",
                                 "year": int(day[:4]), "day": day, "cats": [], "msgs": msgs},
                                ensure_ascii=False) + "\n")
            stats[f"{split}_sessions"] += 1
            stats[f"{split}_messages"] += len(msgs)
    first, last = rows[0]["ts"].date().isoformat(), rows[-1]["ts"].date().isoformat()
    print(json.dumps({"first_day": first, "last_day": last, **stats, **counts, **removed,
                      "names_replaced": scrub.counts["names_replaced"]}))


def message_tokens(tok, item, text):
    """Tokens of `text` after its opener (<sN> [<re> <sM>]), through <eom>, as the model writes them."""
    if item["re"]:
        return reply_tokens(tok, item, text)
    tokens = tok.session_tokens({"year": item["year"], "channel": item["channel"],
                                 "msgs": [{"s": item["speaker"], "text": text}]}, tags=True)
    return tokens[tokens.index(f"<s{item['speaker']}>") + 1:-1]


def target_ok(text):
    toks = text.split()
    return bool(toks) and not is_bot_command(text) and not placeholder_only(toks)


def session_rows(tok, s, wanted, weight, limit, counts):
    """Rows for messages i where wanted(i): context = the messages before it, trimmed to fit."""
    out = []
    for i, m in enumerate(s["msgs"]):
        if not wanted(i):
            continue
        if not target_ok(m["text"]):
            counts["target_not_chat"] += 1
            continue
        item = {"year": s["year"], "channel": s["channel"], "speaker": m["s"], "re": m.get("re")}
        reply = message_tokens(tok, item, m["text"])
        if len(reply) > limit // 2:
            counts["target_too_long"] += 1
            continue
        opener = 3 if item["re"] else 1
        ctx = [{k: v for k, v in x.items() if k in ("s", "text", "re", "img", "photo")}
               for x in s["msgs"][max(0, i - 12):i]]
        while ctx:
            head = len(tok.session_tokens({"year": s["year"], "channel": s["channel"], "msgs": ctx}, tags=True)) - 1
            if head + opener + len(reply) <= limit + 1:
                break
            ctx = ctx[1:]
        out.append({**item, "context": ctx, "tokens": reply, "weight": weight, "source": s["id"]})
    return out


def make_rows(args):
    tok = Tokenizer.load(TOKENIZER)
    four = the_four(group_export())
    mine = set()
    for path in EXPORT.glob("*.jsonl"):
        for line in path.open(encoding="utf-8"):
            m = json.loads(line)
            if m["author_id"] in four:
                mine.add(m["id"])
    skip = {i.rsplit(":", 1)[0] for i in held_out_ids()}
    skip |= {it["id"].rsplit(":", 1)[0] for it in j.read_jsonl(j.JUDGE / "items.jsonl")}
    counts, server = collections.Counter(), []
    for s in j.read_jsonl(CCC / "sessions.jsonl"):
        if s["split"] != "train" or "bot" in s["channel"] or s["id"] in skip:
            continue
        msgs = s["msgs"]
        counts["server_four_messages"] += sum(m.get("source_id") in mine for m in msgs)
        server += session_rows(tok, s, lambda i: msgs[i].get("source_id") in mine, 1.0, args.context, counts)
    counts["server_rows_available"] = len(server)
    random.Random(args.seed).shuffle(server)
    server = server[:args.server_rows]
    group = []
    for s in j.read_jsonl(GROUP):
        if s["split"] == "train":
            group += session_rows(tok, s, lambda i: True, args.group_weight, args.context, counts)
    rows = server + group
    st.write_jsonl(ROWS, rows)
    counts.update(server_rows=len(server), group_rows=len(group))
    print(json.dumps(dict(counts)))
    rng = random.Random(1)
    for r in rng.sample(group, 5) + rng.sample(server, 5):
        last = r["context"][-1]["text"] if r["context"] else "(conversation start)"
        print(f"  {j.one_line(last)[:80]}\n    -> {j.one_line(tok.decode(r['tokens'][:-1]))[:90]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ccc")
    sub.add_parser("group")
    r = sub.add_parser("rows")
    r.add_argument("--server-rows", type=int, default=150000)
    r.add_argument("--group-weight", type=float, default=1.0)
    r.add_argument("--context", type=int, default=256)
    r.add_argument("--seed", type=int, default=1119)
    args = ap.parse_args()
    {"ccc": make_ccc, "group": make_group, "rows": make_rows}[args.cmd](args)


if __name__ == "__main__":
    main()
