"""Gold set for our own reply judge: Claude-graded items and nuance probes, held out from judge training.

Local research only. Everything lives in cache/tomcat_lm/judge_gold/.

  build   from self-train round 1: the 150 items of the blind Claude spot check, plus 3
          replies (kept / in-between / rejected by the LLM judges, or the real reply) for
          each of 160 more prompts, plus nuance probes made from good replies of 40 of those
          prompts (eval-only, never trained on):
            swapped    a judged-good reply from another conversation: coherent, wrong place
            paren      the reply plus a nonsense aside in brackets (AJ's "(...)" example)
            stutter    one word repeated three times, the model's looping failure
            truncated  cut off partway through
          Writes items.md (what graders see, no labels), key.json (labels) and
          heldout_prompts.json (prompt ids the judge must not train on).
  merge   combine Claude grader results (grades_*.json) into gold.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_judge_gold.py build
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_selftrain as st

GOLD = j.PRIVATE / "judge_gold"
SPOT_KEY = GOLD / "spotcheck_key.json"  # the round-1 blind spot check (150 items, Claude grades)
WORDS = re.compile(r"\S+")


def groups_for(prompt_id, cands, grades) -> dict[str, list[int]]:
    g = grades.get(prompt_id)
    out = {"kept": [], "middle": [], "rejected": []}
    if not g or not all(n in g for n in st.PASSES) or len(g["gemini_a"]["candidates"]) != len(cands):
        return out
    for k in range(len(cands)):
        s = [g[n]["candidates"][k] for n in st.PASSES]
        out["kept" if sum(s) >= 8 and min(s) >= 2 else "rejected" if max(s) <= 1 else "middle"].append(k)
    return out


def perturb(kind: str, text: str, other: str, rng) -> str | None:
    words = WORDS.findall(text)
    if kind == "swapped":
        return other
    if kind == "paren":
        aside = WORDS.findall(other)
        if len(aside) < 3:
            return None
        start = rng.randrange(0, max(1, len(aside) - 3))
        return f"{text} ({' '.join(aside[start:start + rng.randint(3, 6)])})"
    if kind == "stutter":
        if len(words) < 3:
            return None
        k = rng.randrange(len(words))
        return " ".join(words[:k] + [words[k]] * 3 + words[k + 1:])
    if kind == "truncated":
        if len(words) < 6:
            return None
        return " ".join(words[: max(2, int(len(words) * rng.uniform(0.35, 0.6)))])
    raise ValueError(kind)


def build(args) -> None:
    out = st.round_dir("round1")
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    cands = st.load_candidates(out)
    grades = json.loads((out / "grades.json").read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    spot = json.loads(SPOT_KEY.read_text(encoding="utf-8"))
    heldout = {r["id"] for r in spot}
    rows = [{"id": r["id"], "text": r["text"], "group": r["group"], "llm": r["llm"], "source": "spotcheck",
             "claude": r.get("claude")} for r in spot]
    fresh = [i for i in prompts if i not in heldout and i in cands
             and all(p in grades.get(i, {}) for p in st.PASSES)]  # every LLM pass graded it
    rng.shuffle(fresh)
    picked = fresh[: args.prompts]
    heldout |= set(picked)
    good_pool = [(i, cands[i][k]["text"]) for i in fresh[args.prompts:] for k in groups_for(i, cands[i], grades)["kept"]
                 if len(WORDS.findall(cands[i][k]["text"])) >= 4]
    for n, i in enumerate(picked):
        g = groups_for(i, cands[i], grades)
        llm = lambda k: [grades[i][p]["candidates"][k] for p in st.PASSES]
        choice = []
        for name in ("kept", "middle", "rejected"):
            if g[name]:
                choice.append((name, rng.choice(g[name])))
        if rng.random() < 0.3 or len(choice) < 3:
            rows.append({"id": i, "text": prompts[i]["real"], "group": "real", "source": "stratified",
                         "llm": [grades[i][p]["real"] for p in st.PASSES]})
        for name, k in choice[:3]:
            rows.append({"id": i, "text": cands[i][k]["text"], "group": name, "source": "stratified", "llm": llm(k)})
        if n < args.probe_prompts:
            base = [k for k in g["kept"] if len(WORDS.findall(cands[i][k]["text"])) >= 4]
            if not base:
                continue
            text = cands[i][rng.choice(base)]["text"]
            rows.append({"id": i, "text": text, "group": "probe_original", "source": "probe"})
            for kind in ("swapped", "paren", "stutter", "truncated"):
                other_id, other = rng.choice([x for x in good_pool if x[0] != i])
                new = perturb(kind, text, other, rng)
                if new and new != text:
                    rows.append({"id": i, "text": new, "group": f"probe_{kind}", "source": "probe", "base": text})
    rng.shuffle(rows)
    blocks = []
    for q, r in enumerate(rows, 1):
        r["q"] = q
        p = prompts[r["id"]]
        lines = [f"### Item {q}  (#{p['channel']}, {p['year']})"]
        for k, m in enumerate(p["context"]):
            extra = " [photo]" if m.get("photo") or m.get("img") else ""
            mark = "   <-- MESSAGE BEING REPLIED TO" if k == p["parent"] else ""
            lines.append(f"member{m['s']}: {j.one_line(m['text'])}{extra}{mark}")
        lines.append(f"CANDIDATE (member{p['speaker']} replying to member{p['re']}): {j.one_line(r['text'])}")
        blocks.append("\n".join(lines))
    GOLD.mkdir(parents=True, exist_ok=True)
    todo = [b for b, r in zip(blocks, rows) if not r.get("claude")]  # spot-check items are graded already
    size = -(-len(todo) // args.chunks)
    for c in range(args.chunks):
        (GOLD / f"items_{c + 1}.md").write_text("\n\n".join(todo[c * size:(c + 1) * size]) + "\n", encoding="utf-8")
    (GOLD / "key.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    (GOLD / "heldout_prompts.json").write_text(json.dumps(sorted(heldout)), encoding="utf-8")
    counts = {}
    for r in rows:
        counts[r["group"]] = counts.get(r["group"], 0) + 1
    print(f"{len(rows)} items over {len(heldout)} held-out prompts: {counts}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    b.add_argument("--prompts", type=int, default=160)
    b.add_argument("--probe-prompts", type=int, default=40)
    b.add_argument("--seed", type=int, default=31)
    b.add_argument("--chunks", type=int, default=3)
    args = ap.parse_args()
    {"build": build}[args.step](args)


if __name__ == "__main__":
    main()
