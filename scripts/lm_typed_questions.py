"""Select explicit Discord question/reply events for a local answer-type study."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

from lm_judge import PRIVATE, SWEEPS, unsuitable
from lm_selftrain import write_jsonl

OUT = SWEEPS / "stage_g/refine_answer_type_20261118/data"
ROOT = SWEEPS / "stage_g"
N = r"(?:\d+(?:[.:/]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|hundred|half|couple|few|zero|none)"
TIME = r"\b(?:mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?|tonight|tomorrow|today|yesterday|noon|midnight|morning|afternoon|evening|next week|last week|later today|in an hour|at \d{1,2}|\d{1,2}:\d{2}|\d{1,2}\s*[ap]\.?m|\d+(?:st|nd|rd|th)|january|february|march|april|june|july|august|september|october|november|december)\b"
PLACE = r"\b(?:near|behind|beside|underneath|across from|next to|in front of|outside of|inside of|downstairs|upstairs|library|hall|office|locker|building|campus|apartment|garage|lot \d+|station|preston|seir|sier|uc|commons|erb|pickard|woolf|greens|liv\+|arbor oaks|mary kay|rotc|petco|petsmart|at the|in the|on the)\b"
STOP = set("a an the or and i you it is to be do are in of me us we for can should they them have was would there what which use using does get want need with some that this more just from your".split())


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def answer_type(q):
    text = q.lower().strip().replace("’", "'")
    if "?" not in text:
        return None
    for kind, pat in (("quantity",r"\bhow (many|much|old|long|often)\b|\bwhat (age|price|number)\b"),
                      ("time",r"\bwhen\b|\bwhat (?:time|date|day)\b"),
                      ("location",r"\bwhere\b|\bwhat (?:building|room|location|area|neighborhood)\b"),
                      ("person",r"\bwho(?:'s| is| was| has| will| can| wants| did| do| took| made| feeds| normally| else)?\b"),
                      ("reason",r"\bwhy\b|\bhow come\b"),
                      ("choice",r"\bor\b")):
        if re.search(pat,text):
            return kind
    return None


def matches_answer_type(kind, question, reply):
    """A shallow answer-form check. It does not verify truth or semantic relevance."""
    text = reply.lower().strip().replace("’", "'")
    if not text or text.endswith("?"):
        return False
    if kind == "quantity":
        return bool(re.search(r"\b"+N+r"\b",text))
    if kind == "time":
        return bool(re.search(TIME,text) or re.fullmatch(N+r"[!. ]*",text))
    if kind == "location":
        return bool(re.search(PLACE,text))
    if kind == "person":
        return bool(re.search(r"^(?:me\b|i (?:am|can|will|did|do|have|was|got)\b|i'll\b|i'm\b|my \w+|the (?:president|officers?|vet|owner)\b)",text)
                    or re.search(r"\b[A-Z][a-z]{2,}\b", reply.lstrip().split(" ",1)[-1])
                    or re.fullmatch(r"[A-Z][a-z]{2,}[!. ]*",reply.strip()))
    if kind == "reason":
        return bool(re.search(r"\b(because|cause|cuz|bc|so that|since|due to|due 2)\b",text))
    if kind == "choice":
        parts = re.split(r"\bor\b", normalize(question))
        if len(parts) != 2:
            return False
        left,right = (set(s.split())-STOP for s in parts)
        distinctive = (left-right) | (right-left)
        return bool(set(normalize(reply).split()) & distinctive or re.search(r"\b(?:both|either|neither|first one|second one|latter|former)\b",text))
    return False


def read(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = read(ROOT/"refine_question_lr_20261118/panel.jsonl")
    blocked = set(json.loads((ROOT/"refine_20261118/data/exclusions.json").read_text())["normalized_messages"])
    blocked.update(normalize(p["context"][p["parent"]]["text"]) for p in panel)
    panel_sessions = {p["id"].rsplit(":",1)[0] for p in panel}
    warm = read(ROOT/"refine_question_lr_20261118/warm.jsonl")
    used_sessions = {r["prompt"]["id"].rsplit(":",1)[0] for r in warm}
    seen_words = {normalize(r["prompt"]["context"][r["prompt"]["parent"]]["text"]) for r in warm}
    for file in (ROOT/"refine_4096_20261118/fresh/prompts.json",ROOT/"refine_20261118/fresh/prompts.json"):
        seen_words.update(normalize(s) for s in json.loads(file.read_text()))
    groups = defaultdict(list)
    with (PRIVATE/"corpus_with_reply_ids/sessions.jsonl").open(encoding="utf8") as corpus:
        for line in corpus:
            s = json.loads(line)
            if s["id"] in panel_sessions or "bot" in s["channel"]:
                continue
            parents = {}
            for i,m in enumerate(s["msgs"]):
                p = parents.get(m.get("reply_to_id"))
                if m.get("source_id"):
                    parents[m["source_id"]] = m
                if not p or p["s"] == m["s"] or any(x.get("img") or x.get("photo") for x in (p,m)):
                    continue
                q,r = p["text"],m["text"]
                if any(unsuitable(t) or "<" in t or "\n" in t for t in (q,r)) or normalize(q) in blocked:
                    continue
                if re.search(r"\b(?:pin|password|passcode|address|social security)\b",q,re.I):
                    continue
                kind = answer_type(q)
                if not matches_answer_type(kind,q,r):
                    continue
                # Single-turn context ensures an exact parent even when other speakers intervened.
                row = dict(id=f"{s['id']}:{i}", session_id=s["id"], corpus_split=s["split"], channel=s["channel"],
                           year=s["year"], parent=0, re=1, speaker=2, context=[{"s":1,"text":q}],
                           real=r, answer_type=kind, source_id=p["source_id"], reply_id=m["source_id"])
                groups[kind].append(row)
    candidates=[r for k in sorted(groups) for r in groups[k]]
    approved_path = OUT/"approved_after_review.json"
    approved = set(json.loads(approved_path.read_text(encoding="utf8")))
    write_jsonl(OUT/"candidates.jsonl",candidates)
    rng=random.Random(1372)
    rng.shuffle(candidates)
    # Prefer native validation/test sessions for evaluation. Deduplicate globally before split.
    candidates.sort(key=lambda r:r["corpus_split"]=="train")
    seen=set()
    clean=[]
    for r in candidates:
        key=normalize(r["context"][0]["text"])
        if key not in seen and r["id"] in approved:
            clean.append(r)
            seen.add(key)
    evalrows=[r for r in clean if r["corpus_split"]!="train"]
    available=[r for r in clean if r["corpus_split"]=="train" and r["session_id"] not in used_sessions and normalize(r["context"][0]["text"]) not in seen_words]
    for k in sorted(groups):
        eligible=[r for r in available if r["answer_type"]==k]
        target=min(12,max(2,sum(r["answer_type"]==k for r in clean)//6))
        evalrows.extend(eligible[:max(0,target-sum(r["answer_type"]==k for r in evalrows))])
    sessions={r["session_id"] for r in evalrows}
    train=[r for r in clean if r["corpus_split"]=="train" and r["session_id"] not in sessions]
    write_jsonl(OUT/"train.jsonl",train)
    write_jsonl(OUT/"eval.jsonl",evalrows)
    summary={label:{"count":len(rows),"types":dict(Counter(r["answer_type"] for r in rows)),"corpus_splits":dict(Counter(r["corpus_split"] for r in rows))} for label,rows in (("train",train),("eval",evalrows))}
    (OUT/"manifest.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    main()
