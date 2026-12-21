"""Persist blind reply comparisons and adapt a local ranker after each vote."""
from __future__ import annotations

from contextlib import closing
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
import random
import re
import sqlite3
from uuid import uuid4

PRIOR = (1.10, .20, .50, -.25)
CHOICES = {"a", "b", "both", "neither", "skip"}
OPEN_QUESTION = re.compile(r"^(?:what|who|when|where|which|why|how)\b|"
                           r"\b(?:know|tell me|remember)\s+(?:what|who|when|where|which|why|how)\b", re.I)
BARE_ANSWER = re.compile(r"(?:yes+|yea+h*|yep|yup|nah|no+|nope|sure|maybe|idk|i don ?t know|"
                         r"i think so|i don ?t think so|probably|not sure|ok|okay|lol)(?: lol)?", re.I)


class StaleCard(ValueError):
    pass


def score(weights, features):
    # Legacy cards included a fourth input for length. Ignore it even when replaying old votes.
    return sum(w * x for w, x in zip(weights, [*features[:3], 1.], strict=True))


def sigmoid(value):
    return 1 / (1 + math.exp(-max(-30., min(30., value))))


def learn(weights, a, b, choice, votes):
    """One regularized logistic update from either a preference or two accept/reject labels."""
    if choice == "skip":
        return weights
    a, b = a[:3], b[:3]
    if choice in {"a", "b"}:
        delta = [x - y for x, y in zip(a, b, strict=True)] + [0.]
        error = float(choice == "a") - sigmoid(score(weights, a) - score(weights, b))
        gradient = [error * x for x in delta]
    else:
        label = float(choice == "both")
        error_a = label - sigmoid(score(weights, a))
        error_b = label - sigmoid(score(weights, b))
        gradient = [(error_a * x + error_b * y) / 2 for x, y in zip([*a, 1.], [*b, 1.], strict=True)]
    rate = .36 / math.sqrt(1 + .04 * votes)
    return tuple(w + rate * (g - .065 * (w - prior))
                 for w, g, prior in zip(weights, gradient, PRIOR, strict=True))


def question_kind(message):
    return "open" if OPEN_QUESTION.search(message.strip()) else "binary"


def choose_pair(options, weights, index, rng, kind):
    normalized = [(o, re.sub(r"\W+", " ", o["text"].casefold()).strip()) for o in options]
    if kind == "open":
        normalized = [(o, text) for o, text in normalized if text and not BARE_ANSWER.fullmatch(text)]
    ordered = sorted(normalized, key=lambda row: score(weights, row[0]["features"]), reverse=True)
    axis = index % 4
    for i, (best, text) in enumerate(ordered):
        n = len(text.split())
        others = [o for o, s in ordered[i + 1:] if SequenceMatcher(None, text, s).ratio() < .86
                  and abs(n - len(s.split())) <= max(2, .35 * max(n, len(s.split())))]
        if others:
            if axis < 3:
                # Invite disagreement about overall quality, style, or coherence.
                alternative = max(others, key=lambda row: .70 * score(weights, row["features"])
                                  + .85 * row["features"][axis])
            else:
                alternative = max(others, key=lambda row: score(PRIOR, row["features"]))
            return (best, alternative) if rng.random() < .5 else (alternative, best)
    return None


def pair_for_prompt(prompt, weights, index, rng):
    # Targeted comparisons explicitly test a generic answer against a reply the
    # user has rated; retain both choices even on an open-ended question.
    if prompt.get("fixed_pair"):
        options = prompt["options"]
        if len(options) != 2 or options[0]["text"] == options[1]["text"]:
            return None
        return tuple(options) if rng.random() < .5 else (options[1], options[0])
    return choose_pair(prompt["options"], weights, index, rng, question_kind(prompt["message"]))


def replay_preferences(rows):
    weights = {kind: PRIOR for kind in ("open", "binary")}
    votes = dict.fromkeys(weights, 0)
    skipped = 0
    compared = prior_correct = learned_correct = 0
    for row in rows:
        answer = row["choice"]
        if answer is None:
            continue
        if answer == "skip":
            skipped += 1
            continue
        a, b = json.loads(row["a_features"]), json.loads(row["b_features"])
        kind = question_kind(row["message"])
        current = weights[kind]
        if answer in {"a", "b"}:
            direction = 1 if answer == "a" else -1
            prior_correct += direction * (score(PRIOR, a) - score(PRIOR, b)) > 0
            learned_correct += direction * (score(current, a) - score(current, b)) > 0
            compared += 1
        weights[kind] = learn(current, a, b, answer, votes[kind])
        votes[kind] += 1
    return weights, votes, skipped, compared, prior_correct, learned_correct


def benchmark_ids(directory):
    """Discover reserved evaluation prompt IDs without inspecting their votes."""
    result = set()
    for path in (directory.parent / "selftrain").glob("ab_judge_benchmark_*/prompts.jsonl"):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    item = json.loads(line)
                    if item.get("benchmark_holdout"):
                        result.add(item["id"])
    return result


def preference_snapshot(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM cards WHERE choice IS NOT NULL ORDER BY id").fetchall()
    reserved = benchmark_ids(database.parent)
    weights, votes, _, pairs, baseline, learned = replay_preferences([row for row in rows if row["prompt"] not in reserved])
    return {"weights": weights, "votes": votes, "decisive": pairs,
            "prior_matches": baseline, "before_vote_matches": learned}


class Review:
    def __init__(self, directory: Path):
        self.directory = directory

    def _connect(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.directory / "votes.sqlite3", timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("""CREATE TABLE IF NOT EXISTS cards (
            id INTEGER PRIMARY KEY, prompt TEXT UNIQUE NOT NULL, message TEXT NOT NULL,
            a TEXT NOT NULL, b TEXT NOT NULL, a_features TEXT NOT NULL, b_features TEXT NOT NULL,
            choice TEXT, voted_at TEXT, token TEXT)""")
        return connection

    def advance(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected a review request.")
        card, choice, token = payload.get("card"), payload.get("choice"), payload.get("token")
        undo = payload.get("undo")
        if (card is None) != (choice is None) or (card is not None and
                (type(card) is not int or not isinstance(choice, str) or choice not in CHOICES)):
            raise ValueError("Choose A, B, both, neither, or skip.")
        if undo is not None and (not isinstance(undo, str) or card is not None):
            raise ValueError("Choose a vote to undo.")
        path = self.directory / "pool.json"
        if not path.is_file():
            return {"status": "preparing"}
        pool = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))["prompts"]}
        for extra in (self.directory / "open_pool.json", *sorted(self.directory.glob("deep10_pool*.json"))):
            if extra.is_file():
                for r in json.loads(extra.read_text(encoding="utf-8"))["prompts"]:
                    pool.setdefault(r["id"], r)
        pool = {pid: row for pid, row in pool.items()
                if pair_for_prompt(row, PRIOR, 0, random.Random(0)) is not None}
        retired_path = self.directory / "archived_judge_generic.json"
        retired = ({row["id"] for row in json.loads(retired_path.read_text(encoding="utf-8"))["prompts"]}
                   if retired_path.is_file() else set())
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if "token" not in {row["name"] for row in db.execute("PRAGMA table_info(cards)")}:
                db.execute("ALTER TABLE cards ADD COLUMN token TEXT")
            if undo is not None:
                latest = db.execute("SELECT id, token FROM cards WHERE choice IS NOT NULL ORDER BY id DESC LIMIT 1").fetchone()
                if latest is None or undo != self._token(latest):
                    raise StaleCard("The last choice has already changed.")
                db.execute("DELETE FROM cards WHERE choice IS NULL")
                db.execute("UPDATE cards SET choice=NULL, voted_at=NULL, token=? WHERE id=?", (uuid4().hex, latest["id"]))
            if card is not None:
                prior = db.execute("SELECT id, token, choice FROM cards WHERE id=?", (card,)).fetchone()
                if (prior is None or (token != self._token(prior) and not (token is None and prior["token"] is None))
                        or (prior["choice"] is not None and prior["choice"] != choice)):
                    raise StaleCard("This card has already changed. Load the next card.")
                if prior["choice"] is None:
                    db.execute("UPDATE cards SET choice=?, voted_at=CURRENT_TIMESTAMP WHERE id=?", (choice, card))
            rows = db.execute("SELECT * FROM cards ORDER BY id").fetchall()
            reserved = benchmark_ids(self.directory)
            weights, votes, _, compared, prior_correct, learned_correct = replay_preferences(
                [row for row in rows if row["prompt"] not in reserved])
            skipped = sum(row["choice"] == "skip" for row in rows)
            # Keep unsubmitted retired cards in the database without continuing
            # to present them. An explicit undo may still reopen one.
            pending = next((r for r in reversed(rows) if r["choice"] is None
                            and (undo is not None or r["prompt"] not in retired)), None)
            latest = next((r for r in reversed(rows) if r["choice"] is not None), None)
            used = {row["prompt"] for row in rows}
            progress = {"rated": sum(row["choice"] is not None and row["choice"] != "skip" for row in rows),
                        "skipped": skipped, "total": len(pool.keys() | used),
                        "undo": self._token(latest) if latest is not None else None,
                        "before_vote": {"pairs": compared, "original_matches": prior_correct,
                                        "learned_matches": learned_correct}}
            if pending is None:
                rng = random.Random(20261118 + len(rows))
                available = [r for pid, r in pool.items() if pid not in used]
                rng.shuffle(available)
                preferred = "open" if len(rows) % 5 != 4 else "binary"
                available.sort(key=lambda r: question_kind(r["message"]) != preferred)
                for prompt in available:
                    kind = question_kind(prompt["message"])
                    pair = pair_for_prompt(prompt, weights[kind], len(rows), rng)
                    if pair is None:
                        continue
                    a, b = pair
                    record = db.execute("INSERT INTO cards (prompt,message,a,b,a_features,b_features,token) "
                                        "VALUES (?,?,?,?,?,?,?) RETURNING id,message,a,b,token",
                                        (prompt["id"], prompt["message"], a["text"], b["text"],
                                         json.dumps(a["features"]), json.dumps(b["features"]), uuid4().hex))
                    pending = record.fetchone()
                    break
            if pending is None:
                return {"status": "complete", **progress}
            return {"status": "ready", **progress, "card": pending["id"], "token": self._token(pending),
                    "message": pending["message"], "a": pending["a"], "b": pending["b"]}

    @staticmethod
    def _token(row):
        return row["token"] or f"legacy-{row['id']}"
