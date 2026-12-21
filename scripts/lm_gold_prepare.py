"""Gold-label grading set: 100 held-out quiz prompts, ~8 candidate replies each, for AJ to grade.

Local research only; nothing leaves the laptop. Builds cache/tomcat_lm/gold_review/labels.sqlite3,
which cache/tomcat_lm/gold_review/gold_server.py serves to AJ's phone over the LAN.

Prompts: real reply-button events from reply_pairs_v1/quiz.jsonl, ONLY "gold" rows:
    int(sha256(row_id).hexdigest(), 16) % 10 == 0,   row_id = f"{session_id}:{reply_index}"
(the same "<session>:<reply message index>" id lm_judge items use). The scorecard uses the other
rows and must also drop any prompt whose parent text equals a gold prompt's parent text.
Text only (no image/photo in the window, no links), lm_judge.unsuitable passes on parent and
reply, the parent within the shown window, spread over channels and days, ~38% questions.
A deterministic 30% of prompts are "locked_eval": never train on them.

Candidates per prompt (shuffled; the page never sees their source):
  real        the member's actual reply
  other_real  a real reply from a different quiz conversation in the same channel with a
              similar word count (drawn from gold rows only, so no scorecard reply leaks in)
  random      3 of the model's 16 samples, uniformly at random (after dropping duplicates,
              cut-off replies and repetition loops)
  reranked    3 picks by mean log p(reply | context) + PMI, where PMI = mean log p(reply |
              context) - mean log p(reply | context with the parent's text blanked); the top
              pick inside each length bucket short (<=2 words) / mid (3-5) / long (>=6), filled
              from the next best overall. A sample can be both random and reranked; it is then
              one candidate with both roles, so a prompt can have fewer than 8.
Sampling matches the dashboard chat (lm_watch.chat_reply): temperature 0.8, top-p 0.95,
up to 80 tokens. CPU only.

Idempotent: prompts already in the database are never rebuilt or deleted, and grades are
never touched. A rerun only adds prompts that are missing (e.g. a larger --count).

    CUDA_VISIBLE_DEVICES= PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_gold_prepare.py
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j

OUT = j.PRIVATE / "gold_review"
DB = OUT / "labels.sqlite3"
PAIRS = j.PRIVATE / "reply_pairs_v1" / "quiz.jsonl"
SESSIONS = j.PRIVATE / "corpus_with_reply_ids" / "sessions.jsonl"
MODEL = j.PRIVATE / "experiments" / "preference_followup_candidate" / "model.pt"
TOKENIZER = j.CORPUS / "tokenizer_6000.json"

CONTEXT = 6            # messages shown before the reply (window grows to keep the parent)
MAX_GAP = 20           # parent at most this many messages before the reply
SAMPLES = 16
TEMPERATURE, TOP_P, MAX_TOKENS = 0.8, 0.95, 80   # lm_watch.chat_reply defaults (dashboard chat)
RANDOM_PICKS = 3
QUESTION_SHARE = 0.38
LOCKED_SHARE = 0.30
CHANNEL_CAP = 0.15
DAY_CAP = 2
SEED = 20261118
WORDS = re.compile(r"[A-Za-z0-9']+")
QUESTION_START = re.compile(r"^(who|what|when|where|why|how|which|is|are|was|were|do|does|did|can|could|"
                            r"would|will|should|has|have|anyone|any)\b", re.I)
# Replies that lean on something the model can't see (a picture, a video, a link).
NEEDS_MEDIA = re.compile(r"\b(pics?|pictures?|photos?|videos?|vids?|screenshots?|images?|gifs?|links?|"
                         r"look at (this|that|him|her|them|these)|this one|that one|attached)\b", re.I)
BUCKETS = (("short", lambda w: w <= 2), ("mid", lambda w: 3 <= w <= 5), ("long", lambda w: w >= 6))

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS prompts (
    prompt_id TEXT PRIMARY KEY,          -- quiz row id "<session_id>:<reply_index>"
    position INTEGER NOT NULL UNIQUE,    -- order on the page
    session_id TEXT NOT NULL, channel TEXT NOT NULL, day TEXT NOT NULL, year INTEGER NOT NULL,
    is_question INTEGER NOT NULL, locked_eval INTEGER NOT NULL,
    context_json TEXT NOT NULL,          -- [{"s", "text", "re"?}], parent included
    parent INTEGER NOT NULL,             -- index of the replied-to message in context
    speaker INTEGER NOT NULL, re INTEGER NOT NULL,
    reply_source_id TEXT NOT NULL, target_source_id TEXT NOT NULL,
    created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS candidates (
    candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id TEXT NOT NULL REFERENCES prompts(prompt_id),
    position INTEGER NOT NULL,           -- shuffled display order within the prompt
    text TEXT NOT NULL,
    source TEXT NOT NULL,                -- real | other_real | random | reranked | random+reranked
    roles_json TEXT NOT NULL,
    meta_json TEXT NOT NULL,             -- model path, seed, scores, bucket, origin row (server-side only)
    UNIQUE (prompt_id, position));
CREATE TABLE IF NOT EXISTS grades (      -- append-only; the latest row per candidate is current
    grade_id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id INTEGER NOT NULL REFERENCES candidates(candidate_id),
    grade TEXT NOT NULL CHECK (grade IN ('good', 'meh', 'bad')),
    created_at TEXT NOT NULL, client TEXT);
CREATE TABLE IF NOT EXISTS notes (       -- append-only; the latest row per prompt is current
    note_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prompt_id TEXT NOT NULL REFERENCES prompts(prompt_id),
    note TEXT NOT NULL, created_at TEXT NOT NULL, client TEXT);
CREATE INDEX IF NOT EXISTS grades_by_candidate ON grades(candidate_id, grade_id);
CREATE INDEX IF NOT EXISTS notes_by_prompt ON notes(prompt_id, note_id);
CREATE INDEX IF NOT EXISTS candidates_by_prompt ON candidates(prompt_id, position);
"""


def rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(j.ROOT).as_posix()
    except ValueError:
        return str(path)


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def h(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def row_id(row: dict) -> str:
    return f"{row['session_id']}:{row['reply_index']}"


def is_gold(rid: str) -> bool:
    return h(rid) % 10 == 0


def gold_rows(rows: list[dict]) -> list[dict]:
    """The gold item rows (the only rows this grading set may use), in input order."""
    return [r for r in rows if is_gold(row_id(r))]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def words(text: str) -> int:
    return len(text.split())


def is_question(text: str) -> bool:
    return "?" in text or bool(QUESTION_START.match(text.strip()))


def media(m: dict) -> bool:
    return bool(m.get("img") or m.get("photo"))


def load_quiz_sessions(path: Path, wanted: set[str]) -> dict[str, dict]:
    """Quiz sessions only. Other splits' lines are skipped unparsed (the test split stays unread)."""
    out = {}
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if '"split": "quiz"' not in line[:400]:
                continue
            s = json.loads(line)
            if s.get("split") == "quiz" and s["id"] in wanted:
                out[s["id"]] = s
    return out


def eligible_item(row: dict, session: dict) -> dict | None:
    """One gold quiz row as a prompt item, or None if it is not a fair text-only prompt.

    The window is the last CONTEXT messages before the reply; a parent further back (up to
    MAX_GAP) is kept as the first message, with the skipped count shown on the page. The parent,
    the reply and everything between them must be text only, without links. Older messages may
    carry a photo (shown as "[image]", and the model sees its usual image marker).
    """
    msgs, p, r = session["msgs"], row["target_index"], row["reply_index"]
    if not 0 <= p < r < len(msgs) or r - p > MAX_GAP or "bot" in session["channel"]:
        return None
    parent, reply = msgs[p], msgs[r]
    if parent.get("source_id") != row["target_source_id"] or reply.get("source_id") != row["reply_source_id"]:
        raise ValueError(f"reply ids disagree with the source for {row_id(row)}")
    if parent["s"] == reply["s"] or reply.get("re") != parent["s"]:
        return None
    if any(media(m) or "http" in m["text"].lower() for m in msgs[p:r + 1]):
        return None
    if j.unsuitable(parent["text"]) or j.unsuitable(reply["text"]):
        return None
    if len(WORDS.findall(parent["text"])) < 3 or not WORDS.findall(reply["text"]):
        return None
    if NEEDS_MEDIA.search(reply["text"]) or NEEDS_MEDIA.search(parent["text"]):
        return None
    tail = max(0, r - CONTEXT)
    indices = list(range(tail, r)) if p >= tail else [p] + list(range(r - CONTEXT + 1, r))
    context = []
    for k, i in enumerate(indices):
        m = {key: msgs[i][key] for key in ("s", "text", "re", "img", "photo") if key in msgs[i]}
        if k and i - indices[k - 1] > 1:
            m["gap_before"] = i - indices[k - 1] - 1
        context.append(m)
    return {"id": row_id(row), "session_id": session["id"], "channel": session["channel"],
            "day": session["day"], "year": session["year"], "context": context, "parent": indices.index(p),
            "speaker": reply["s"], "re": reply["re"], "real": reply["text"],
            "reply_source_id": row["reply_source_id"], "target_source_id": row["target_source_id"],
            "is_question": is_question(parent["text"])}


def select(items: list[dict], count: int, seed: int = SEED) -> list[dict]:
    """Deterministic greedy spread. Each pick is the item that keeps the set most even, in this
    order: question quota (QUESTION_SHARE) not yet full, fewest picks from its session, its day
    not over DAY_CAP, fewest picks from its channel, then a fixed hash order."""
    pool = sorted(items, key=lambda it: h(f"gold-order|{seed}|{it['id']}"))
    questions = round(count * QUESTION_SHARE)
    quota = {True: questions, False: count - questions}
    sessions, days, channels, kinds = (collections.Counter() for _ in range(4))
    picked, left = [], list(pool)
    while left and len(picked) < count:
        def cost(k):
            it = left[k]
            return (kinds[it["is_question"]] >= quota[it["is_question"]], sessions[it["session_id"]],
                    max(0, days[it["day"]] + 1 - DAY_CAP), channels[it["channel"]], k)
        it = left.pop(min(range(len(left)), key=cost))
        picked.append(it)
        sessions[it["session_id"]] += 1
        days[it["day"]] += 1
        channels[it["channel"]] += 1
        kinds[it["is_question"]] += 1
    return picked


def mark_locked(ids: list[str], share: float = LOCKED_SHARE) -> set[str]:
    """Exactly round(share * n) of these ids, by hash rank (independent of order)."""
    ranked = sorted(ids, key=lambda i: h(f"locked_eval|{i}"))
    return set(ranked[:round(share * len(ids))])


def other_real(item: dict, pool: list[dict], taken: set[str], rng: random.Random) -> dict | None:
    """A real reply from another quiz conversation: same channel, closest word count."""
    real_key = item["real"].strip().lower()
    options = [o for o in pool if o["session_id"] != item["session_id"] and o["real"].strip().lower() != real_key]
    same = [o for o in options if o["channel"] == item["channel"]]
    fallback = not same
    options = same or options
    if not options:
        return None
    target = words(item["real"])
    rng.shuffle(options)
    best = min(options, key=lambda o: (o["id"] in taken, abs(words(o["real"]) - target)))
    return {"text": best["real"], "origin": best["id"], "channel_fallback": fallback}


def repetition_loop(text: str) -> bool:
    """An obvious generation loop. Member-style stretching ("LMFAOOOO", "RIGHT!!!!", a row of
    the same emoji, "hahaha") is NOT a loop and is kept: that is the voice being graded."""
    toks = [t for t in (w.strip(".,!?;:'\"()").lower() for w in text.split()) if t]
    if len(toks) >= 5:
        _, n = collections.Counter(toks).most_common(1)[0]
        if n >= 4 and n / len(toks) > 0.4:
            return True
    for size, times in ((1, 4), (2, 3), (3, 3), (4, 3), (5, 3)):
        for i in range(len(toks) - times * size + 1):
            gram = toks[i:i + size]
            if all(toks[i + r * size:i + (r + 1) * size] == gram for r in range(1, times)):
                return True
    return any(len(m.group(0)) >= 40 for m in re.finditer(r"(.{2,12}?)\1{3,}", text))


def rerank(samples: list[dict]) -> list[int]:
    """Indices of the reranked picks: best per length bucket, then next best overall."""
    order = sorted(range(len(samples)), key=lambda k: -samples[k]["scores"]["rerank"])
    picks = []
    for _, test in BUCKETS:
        inside = [k for k in order if test(words(samples[k]["text"]))]
        if inside:
            picks.append(inside[0])
    for k in order:
        if len(picks) >= 3:
            break
        if k not in picks:
            picks.append(k)
    return picks[:3]


def store(conn: sqlite3.Connection, built: list[dict]) -> int:
    """Insert new prompts and their candidates. Existing prompts are left exactly as they are."""
    conn.executescript(SCHEMA)
    have = {r[0] for r in conn.execute("SELECT prompt_id FROM prompts")}
    position = conn.execute("SELECT COALESCE(MAX(position), -1) FROM prompts").fetchone()[0]
    added = 0
    with conn:
        for item in built:
            if item["id"] in have:
                continue
            position += 1
            conn.execute(
                "INSERT INTO prompts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (item["id"], position, item["session_id"], item["channel"], item["day"], item["year"],
                 int(item["is_question"]), int(item["locked_eval"]),
                 json.dumps(item["context"], ensure_ascii=False), item["parent"], item["speaker"], item["re"],
                 item["reply_source_id"], item["target_source_id"], now()))
            for k, c in enumerate(item["candidates"]):
                conn.execute("INSERT INTO candidates (prompt_id, position, text, source, roles_json, meta_json)"
                             " VALUES (?,?,?,?,?,?)",
                             (item["id"], k, c["text"], "+".join(c["roles"]), json.dumps(c["roles"]),
                              json.dumps(c["meta"], ensure_ascii=False)))
            have.add(item["id"])
            added += 1
    return added


class Sampler:
    """The chat model on CPU: 16 samples per prompt and their context-fit scores."""

    def __init__(self, model_path: Path, tokenizer_path: Path, threads: int):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        import torch
        import lm_sample
        from lm_tokenizer import Tokenizer
        torch.set_num_threads(threads)
        self.torch, self.lm_sample = torch, lm_sample
        self.tok = Tokenizer.load(tokenizer_path)
        self.device = torch.device("cpu")
        self.model, self.step = lm_sample.load_model(model_path, self.tok, self.device)
        self.banned = lm_sample.chat_banned_ids(self.tok)
        self.limit = self.model.cfg.max_length

    def opener(self, item):
        return [f"<s{item['speaker']}>", "<re>", f"<s{item['re']}>"]

    def prefix(self, item, context=None):
        session = {"year": item["year"], "channel": item["channel"], "msgs": context or item["context"]}
        return self.tok.session_tokens(session, tags=True)[:-1] + self.opener(item)

    def fits(self, item) -> dict | None:
        """Trim the oldest messages before the parent until prompt + MAX_TOKENS fits the model."""
        while len(self.prefix(item)) > self.limit - MAX_TOKENS:
            drop = next((k for k in range(len(item["context"])) if k != item["parent"]), None)
            if drop is None or drop > item["parent"] and len(item["context"]) - drop <= 1:
                return None  # only the parent (and at most one message after it) would be left
            context = [dict(m) for m in item["context"]]
            gone = context.pop(drop)
            if drop < len(context) and drop > item["parent"]:  # the next message now follows a longer gap
                context[drop]["gap_before"] = context[drop].get("gap_before", 0) + gone.get("gap_before", 0) + 1
            context[0].pop("gap_before", None)
            item = {**item, "context": context, "parent": item["parent"] - (drop < item["parent"])}
        return item

    def sample(self, item, seed: int) -> tuple[list[dict], collections.Counter]:
        import lm_selftrain as st
        torch = self.torch
        generator = torch.Generator().manual_seed(seed)
        with torch.inference_mode():
            rows = self.lm_sample.generate_replies(self.model, self.tok, self.prefix(item), SAMPLES, MAX_TOKENS,
                                                   TEMPERATURE, TOP_P, self.banned, generator)
        seen, out, why = set(), [], collections.Counter()
        for k, tokens in enumerate(rows):
            if tokens is None:
                why["cut_off_or_unsendable"] += 1
                continue
            text = st.reply_text(self.tok, self.opener(item), tokens)
            key = " ".join(text.lower().split())
            if not key:
                why["empty"] += 1
            elif key in seen:
                why["duplicate"] += 1
            elif "http" in key or repetition_loop(text):
                why["loop_or_link"] += 1
            else:
                seen.add(key)
                out.append({"text": text, "tokens": tokens, "sample_index": k})
        return out, why

    def logp(self, prefixes: list[list[str]], replies: list[list[str]]) -> list[tuple[float, int]]:
        torch = self.torch
        pad = self.tok.id["<pad>"]
        rows = [[self.tok.id[t] for t in p + r] for p, r in zip(prefixes, replies)]
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
        with torch.inference_mode():
            logits = self.model(ids).float().log_softmax(-1)
        out = []
        for i, (p, r) in enumerate(zip(prefixes, replies)):
            pos = torch.arange(len(p) - 1, len(p) + len(r) - 1)
            target = ids[i, len(p):len(p) + len(r)]
            out.append((float(logits[i, pos, target].sum()), len(r)))
        return out

    def score(self, item, samples: list[dict]) -> None:
        if not samples:
            return
        blank = [dict(m) for m in item["context"]]
        blank[item["parent"]]["text"] = ""
        with_ctx = self.logp([self.prefix(item)] * len(samples), [s["tokens"] for s in samples])
        no_parent = self.logp([self.prefix(item, blank)] * len(samples), [s["tokens"] for s in samples])
        for s, (lp, n), (lp0, _) in zip(samples, with_ctx, no_parent):
            mean, pmi = lp / n, (lp - lp0) / n
            s["scores"] = {"mean_logp": round(mean, 4), "pmi": round(pmi, 4),
                           "rerank": round(mean + pmi, 4), "tokens": n}


def build(item: dict, sampler: Sampler, pool: list[dict], taken: set[str], locked: bool,
          model_path: Path) -> tuple[dict, collections.Counter]:
    seed = h(f"gold-sample|{item['id']}") % (1 << 31)
    rng = random.Random(seed)
    samples, why = sampler.sample(item, seed)
    sampler.score(item, samples)
    cands = [{"text": item["real"], "roles": ["real"], "meta": {"origin": item["id"]}}]
    other = other_real(item, pool, taken, rng)
    if other:
        taken.add(other["origin"])
        cands.append({"text": other["text"], "roles": ["other_real"],
                      "meta": {"origin": other["origin"], "channel_fallback": other["channel_fallback"]}})
    used = {" ".join(c["text"].lower().split()) for c in cands}
    kept = [s for s in samples if " ".join(s["text"].lower().split()) not in used]
    why["matched_a_real_reply"] += len(samples) - len(kept)
    samples = kept
    randoms = set(rng.sample(range(len(samples)), min(RANDOM_PICKS, len(samples))))
    reranked = rerank(samples)
    common = {"model": rel(model_path), "model_step": sampler.step,
              "sampling_seed": seed, "temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS,
              "samples_drawn": SAMPLES, "samples_kept": len(samples)}
    for k, s in enumerate(samples):
        roles = (["random"] if k in randoms else []) + (["reranked"] if k in reranked else [])
        if roles:
            bucket = next(name for name, test in BUCKETS if test(words(s["text"])))
            meta = {**common, "sample_index": s["sample_index"], "scores": s["scores"], "bucket": bucket}
            if k in reranked:
                meta["rerank_rank"] = reranked.index(k)
            cands.append({"text": s["text"], "roles": roles, "meta": meta})
    rng.shuffle(cands)
    return {**item, "locked_eval": locked, "candidates": cands}, why


def check_room(have: int, new: int, count: int) -> str | None:
    """Refusal message when adding `new` prompts would push an existing database past `count`."""
    if have and new and have + new > count:
        return (f"refusing: the database already has {have} prompts and this selection would add "
                f"{new} different ones (over --count {count}). Raise --count to add them.")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only: the GPU belongs to another job

    rows = j.read_jsonl(PAIRS)
    if any(r["split"] != "quiz" for r in rows):
        raise SystemExit("reply_pairs_v1/quiz.jsonl contains a non-quiz row")
    gold = gold_rows(rows)
    sessions = load_quiz_sessions(SESSIONS, {r["session_id"] for r in gold})
    eligible = [it for it in (eligible_item(r, sessions[r["session_id"]]) for r in gold) if it]
    print(f"{len(rows)} quiz rows, {len(gold)} gold, {len(eligible)} eligible text-only prompts")

    args.db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(args.db)
    conn.executescript(SCHEMA)
    have = {r[0] for r in conn.execute("SELECT prompt_id FROM prompts")}
    grades_before = conn.execute("SELECT COUNT(*) FROM grades").fetchone()[0]

    sampler = Sampler(MODEL, TOKENIZER, args.threads)
    fitted = [f for f in (sampler.fits(it) for it in eligible) if f]
    chosen = select(fitted, args.count)
    new = [it for it in chosen if it["id"] not in have]
    print(f"{len(fitted)} fit the model's context; selected {len(chosen)}; "
          f"{len(chosen) - len(new)} already in the database, {len(new)} to build")
    if not new:
        print("nothing to add; database unchanged")
    refusal = check_room(len(have), len(new), args.count)
    if refusal:
        raise SystemExit(refusal)
    locked = mark_locked([it["id"] for it in new])
    taken = {json.loads(m)["origin"] for (m,) in conn.execute(
        "SELECT meta_json FROM candidates WHERE source = 'other_real'")} | {it["id"] for it in chosen}
    built, why = [], collections.Counter()
    started = time.perf_counter()
    for n, it in enumerate(new, 1):
        b, w = build(it, sampler, eligible, taken, it["id"] in locked, MODEL)
        built.append(b)
        why.update(w)
        if n % 10 == 0 or n == len(new):
            print(f"  built {n}/{len(new)} ({time.perf_counter() - started:.0f}s); drops so far {dict(why)}",
                  flush=True)
    added = store(conn, built)
    assert conn.execute("SELECT COUNT(*) FROM grades").fetchone()[0] == grades_before
    stored = conn.execute("SELECT value FROM meta WHERE key = 'sample_drops'").fetchone()
    drops = collections.Counter(json.loads(stored[0]) if stored else {}) + why
    with conn:
        conn.execute("INSERT OR REPLACE INTO meta VALUES ('sample_drops', ?)", (json.dumps(dict(drops)),))

    mix = collections.Counter(s for (s,) in conn.execute("SELECT source FROM candidates"))
    per_prompt = collections.Counter(n for (n,) in conn.execute(
        "SELECT COUNT(*) FROM candidates GROUP BY prompt_id"))
    prompts = conn.execute("SELECT COUNT(*), SUM(is_question), SUM(locked_eval), COUNT(DISTINCT channel),"
                           " COUNT(DISTINCT day) FROM prompts").fetchone()
    channels = dict(conn.execute("SELECT channel, COUNT(*) FROM prompts GROUP BY channel ORDER BY 2 DESC"))
    manifest = {
        "built_at": now(), "database": rel(args.db),
        "gold_rule": "int(sha256(f'{session_id}:{reply_index}').hexdigest(), 16) % 10 == 0 on reply_pairs_v1/quiz.jsonl",
        "scorecard_note": "Scorecard: use only non-gold rows and drop prompts whose parent text equals a gold parent text.",
        "sources": {"quiz_pairs": {"path": "cache/tomcat_lm/reply_pairs_v1/quiz.jsonl", "sha256": sha256_file(PAIRS)},
                    "sessions": {"path": "cache/tomcat_lm/corpus_with_reply_ids/sessions.jsonl",
                                 "sha256": sha256_file(SESSIONS), "splits_read": ["quiz"]},
                    "model": {"path": "cache/tomcat_lm/experiments/preference_followup_candidate/model.pt",
                              "sha256": sha256_file(MODEL), "step": sampler.step},
                    "tokenizer": {"path": "cache/tomcat_lm/corpus_v2/tokenizer_6000.json",
                                  "sha256": sha256_file(TOKENIZER)},
                    "builder": {"path": "scripts/lm_gold_prepare.py", "sha256": sha256_file(Path(__file__))}},
        "settings": {"count": args.count, "context": CONTEXT, "max_gap": MAX_GAP, "samples": SAMPLES,
                     "temperature": TEMPERATURE, "top_p": TOP_P, "max_tokens": MAX_TOKENS,
                     "random_picks": RANDOM_PICKS, "question_share": QUESTION_SHARE,
                     "locked_share": LOCKED_SHARE, "channel_cap": CHANNEL_CAP, "day_cap": DAY_CAP, "seed": SEED,
                     "rerank": "mean log p(reply|context) + [mean log p(reply|context) - mean log p(reply|parent text blanked)]"},
        "counts": {"quiz_rows": len(rows), "gold_rows": len(gold), "eligible": len(eligible), "fit": len(fitted),
                   "prompts": prompts[0], "questions": prompts[1], "locked_eval": prompts[2],
                   "channels": prompts[3], "days": prompts[4], "candidates": sum(mix.values()),
                   "added_this_run": added, "source_mix": dict(mix),
                   "candidates_per_prompt": {str(k): v for k, v in sorted(per_prompt.items())},
                   "sample_drops_all_builds": dict(drops), "prompts_per_channel": channels,
                   "grades_at_build": grades_before},
    }
    manifest_path = args.db.parent / "manifest.json"
    if added or not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    else:
        print(f"no prompts added; left {rel(manifest_path)} as it was")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
