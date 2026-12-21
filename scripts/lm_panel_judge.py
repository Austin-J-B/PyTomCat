"""Outside-LLM reply judges, checked against AJ's own grades, then used to compare chat models.

calibrate   Grade every reply AJ has graded or voted on with one or more OpenRouter models, and
            report how often each model agrees with AJ:
              gold      AJ's good/meh/bad grades (gold_review/labels.sqlite3, 742 replies on 100
                        prompts): of reply pairs AJ graded differently within a prompt, the share
                        the judge orders the same way (ties count half). "model only" leaves out
                        the real member replies, which are easy.
              ab        AJ's blind A/B votes (ab_check/*.sqlite3): on cards where AJ picked a side,
                        the share where the judge prefers that side (ties half).
              review    the older one-message "which reply is better?" votes (ab_review/votes.sqlite3).
            A "shorter reply wins" rule is reported next to the judges as a floor.
compare     Grade replies written by several chat models on held-out server moments, all models'
            replies for a moment in one call (plus the real reply, hidden), and report each model's
            mean grade and pass rate (grade 3) with 95% intervals from resampling moments, and
            paired head-to-head differences.

One call grades every reply for one conversation, which is the main cost saver: the conversation
is sent once, not once per reply. Reasoning is off unless --reasoning low. Every request uses
provider data_collection=deny; responses are cached per (model, prompt), so reruns cost nothing.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_panel_judge.py calibrate --models google/gemini-3.1-flash-lite,openai/gpt-6-luna
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_panel_judge.py calibrate-report
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_judge_auto as auto

OUT = j.PRIVATE / "panel_judge"
URL = "https://openrouter.ai/api/v1/chat/completions"
GOLD = j.PRIVATE / "gold_review" / "labels.sqlite3"
AB_DIR = j.PRIVATE / "ab_check"
REVIEW = j.PRIVATE / "ab_review" / "votes.sqlite3"
AJ_GRADE = {"good": 2, "meh": 1, "bad": 0}


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


def ro(path: Path) -> sqlite3.Connection:
    """Read-only: these databases hold AJ's votes and must never be written."""
    c = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    return c


# ---------------------------------------------------------------- calibration items

def gold_items() -> list[dict]:
    c = ro(GOLD)
    latest = {}
    for r in c.execute("select candidate_id, grade from grades order by grade_id"):
        latest[r["candidate_id"]] = r["grade"]
    items = []
    for p in c.execute("select * from prompts order by position"):
        opts = [{"text": r["text"], "source": r["source"], "aj": AJ_GRADE[latest[r["candidate_id"]]]}
                for r in c.execute("select * from candidates where prompt_id=? order by position", (p["prompt_id"],))
                if r["candidate_id"] in latest]
        if len(opts) >= 2:
            items.append({"id": "gold:" + p["prompt_id"], "kind": "gold", "context": json.loads(p["context_json"]),
                          "parent": p["parent"], "speaker": p["speaker"], "re": p["re"], "options": opts})
    return items


def ab_items() -> list[dict]:
    items = []
    for path in sorted(AB_DIR.glob("*.sqlite3")):
        c = ro(path)
        latest = {}
        for r in c.execute("select card_id, choice from votes order by vote_id"):
            latest[r["card_id"]] = r["choice"]
        for r in c.execute("select * from cards"):
            vote = latest.get(r["card_id"])
            if not vote:
                continue
            ctx = json.loads(r["context_json"])
            parent = ctx[r["parent"]] if r["parent"] is not None and r["parent"] < len(ctx) else ctx[-1]
            items.append({"id": f"ab:{path.stem}:{r['card_id']}", "kind": "ab", "context": ctx,
                          "parent": r["parent"], "speaker": "R", "re": parent.get("s"),
                          "options": [{"text": r["left_text"]}, {"text": r["right_text"]}], "vote": vote})
    return items


def review_items() -> list[dict]:
    c = ro(REVIEW)
    items = []
    for r in c.execute("select * from cards where choice in ('a','b','both','neither')"):
        items.append({"id": f"review:{r['id']}", "kind": "review", "context": [{"s": 1, "text": r["message"]}],
                      "parent": 0, "speaker": 2, "re": 1, "options": [{"text": r["a"]}, {"text": r["b"]}],
                      "vote": {"a": "a", "b": "b", "both": "both_good", "neither": "both_bad"}[r["choice"]]})
    return items


# ---------------------------------------------------------------- OpenRouter

def session_from(env: Path):
    import lm_cat_facts_agents as agents
    return agents.session_from(env)


def order_for(item_id: str, n: int, seed: int = 0) -> list[int]:
    order = list(range(n))
    random.Random(f"{item_id}|{seed}").shuffle(order)
    return order


def prompt_for(item: dict, order: list[int]) -> str:
    return auto.llm_prompt({**item, "options": [item["options"][k] for k in order]})


def call_local(model: str, system: str, user: str, reasoning: str | None, max_tokens: int):
    """A model served on this machine by llama.cpp's llama-server (OpenAI-style API, free, nothing leaves
    the laptop). Names look like "local:inkling2mini"; LOCAL_JSON adds request fields (e.g. template kwargs)."""
    import requests
    body = {"model": model.split(":", 1)[1], "temperature": 0, "max_tokens": max_tokens, "cache_prompt": True,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            **LOCAL_JSON}
    t = time.monotonic()
    resp = requests.post(LOCAL_URL, json=body, timeout=1800)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    msg = data["choices"][0]["message"]
    u = data.get("usage") or {}
    timings = data.get("timings") or {}
    return msg.get("content") or "", {
        "prompt_tokens": int(u.get("prompt_tokens") or 0), "completion_tokens": int(u.get("completion_tokens") or 0),
        "reasoning_tokens": len((msg.get("reasoning_content") or "").split()), "cost": 0.0,
        "cached_tokens": int(timings.get("cache_n") or 0), "seconds": time.monotonic() - t,
        "finish_reason": data["choices"][0].get("finish_reason")}


LOCAL_URL = "http://127.0.0.1:8790/v1/chat/completions"
LOCAL_JSON: dict = {}


def call(session, model: str, system: str, user: str, reasoning: str | None, max_tokens: int):
    if model.startswith("local:"):
        return call_local(model, system, user, reasoning, max_tokens)
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "provider": {"data_collection": "deny"}, "usage": {"include": True}}
    body["reasoning"] = {"effort": "low"} if reasoning == "low" else {"enabled": False}
    last = ""
    for attempt in range(5):
        resp = session.post(URL, json=body, timeout=300)
        if resp.status_code in (408, 429, 500, 502, 503, 529) or (resp.status_code == 402 and "in_flight" in resp.text):
            last = f"HTTP {resp.status_code}"
            time.sleep(8 * (attempt + 1))
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        if "choices" not in data:
            raise RuntimeError(f"no choices: {json.dumps(data)[:300]}")
        u = data.get("usage") or {}
        details = u.get("completion_tokens_details") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        return data["choices"][0]["message"].get("content") or "", {
            "prompt_tokens": int(u.get("prompt_tokens") or 0), "completion_tokens": int(u.get("completion_tokens") or 0),
            "reasoning_tokens": int(details.get("reasoning_tokens") or 0), "cached_tokens": int(cached),
            "cost": float(u.get("cost") or 0), "provider": data.get("provider")}
    raise RuntimeError(f"gave up after retries ({last})")


def grade_items(items, model, session, reasoning=None, workers=8, max_tokens=300, rubric=None, tag="", seed=0,
                budget=None):
    """item id -> score per option (in the item's own option order), or missing when unparsable.

    Returns (scores, usage). Stops sending new calls once `budget` dollars are spent this run."""
    rubric = rubric or auto.RUBRIC
    raw = OUT / "raw" / (slug(model) + (f"_{reasoning}" if reasoning else "") + tag)
    raw.mkdir(parents=True, exist_ok=True)
    spent = [0.0]
    usage = collections.Counter()
    errors = collections.Counter()

    def one(item):
        order = order_for(item["id"], len(item["options"]), seed)
        user = prompt_for(item, order)
        path = raw / (hashlib.sha1(item["id"].encode()).hexdigest()[:16] + ".json")
        key = [model, str(reasoning), rubric, user] + ([json.dumps(LOCAL_JSON, sort_keys=True), str(max_tokens)]
                                                       if model.startswith("local:") else [])
        sha = hashlib.sha256("\n".join(key).encode("utf-8")).hexdigest()
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("sha") == sha:
                return item, order, saved["text"], saved["usage"], True
        if budget is not None and spent[0] >= budget:
            return item, order, None, {}, False
        try:
            text, u = call(session, model, rubric, user, reasoning, max_tokens)
        except Exception as e:  # noqa: BLE001 - one bad call must not stop the rest
            errors[str(e)[:90]] += 1
            return item, order, None, {}, False
        spent[0] += u.get("cost", 0)
        path.write_text(json.dumps({"sha": sha, "model": model, "id": item["id"], "order": order, "text": text,
                                    "usage": u}, ensure_ascii=False) + "\n", encoding="utf-8")
        return item, order, text, u, False

    scores = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        for item, order, text, u, was_cached in ex.map(one, items):
            if not was_cached:
                usage.update({k: v for k, v in u.items() if isinstance(v, (int, float))})
            usage["calls"] += 0 if was_cached else (1 if text is not None else 0)
            usage["cached_calls"] += 1 if was_cached else 0
            got = parse_scores(text, len(order))
            if got is None:
                usage["unparsable"] += 1
                continue
            by_option = dict(zip(order, got))
            scores[item["id"]] = [by_option[k] for k in range(len(order))]
    if errors:
        print(f"  {model}: errors {dict(errors)}", flush=True)
    return scores, usage


def parse_scores(text, n):
    if text is None:
        return None
    for m in re.finditer(r"\{.*?\}", text, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        s = obj.get("scores") if isinstance(obj, dict) else None
        if isinstance(s, list) and len(s) == n and all(isinstance(x, (int, float)) for x in s):
            return [float(x) for x in s]
    return None


# ---------------------------------------------------------------- agreement with AJ

def pair_agreement(items, scores, model_only=False):
    """Within-prompt pairs AJ graded differently: share ordered the same way by the judge (ties half)."""
    hits = n = 0.0
    for it in items:
        s = scores.get(it["id"])
        if s is None:
            continue
        opts = [(o, x) for o, x in zip(it["options"], s) if not (model_only and o["source"] in ("real", "other_real"))]
        for a in range(len(opts)):
            for b in range(a + 1, len(opts)):
                (oa, sa), (ob, sb) = opts[a], opts[b]
                if oa["aj"] == ob["aj"]:
                    continue
                n += 1
                hits += 0.5 if sa == sb else float((sa > sb) == (oa["aj"] > ob["aj"]))
    return hits / n if n else float("nan"), int(n)


def vote_agreement(items, scores):
    """Decided A/B cards: share where the judge prefers the side AJ picked (ties half).
    Also: of AJ's "both bad" cards, the share the judge grades both replies 0-1."""
    hits = n = 0.0
    bad_hits = bad_n = 0
    for it in items:
        s = scores.get(it["id"])
        if s is None:
            continue
        if it["vote"] in ("a", "b"):
            n += 1
            want = 0 if it["vote"] == "a" else 1
            hits += 0.5 if s[0] == s[1] else float(s[want] > s[1 - want])
        elif it["vote"] == "both_bad":
            bad_n += 1
            bad_hits += max(s) <= 1
    return (hits / n if n else float("nan"), int(n), bad_hits / bad_n if bad_n else float("nan"), bad_n)


def shorter_rule(items):
    """Floor: the shorter reply scores higher (word count), as 'scores' for the same checks."""
    return {it["id"]: [-len(o["text"].split()) for o in it["options"]] for it in items}


def interval(hits_fn, items, scores, reps=1000, seed=7):
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        sample = [items[rng.randrange(len(items))] for _ in items]
        relabeled, sc = [], {}
        for k, it in enumerate(sample):
            nid = f"{it['id']}#{k}"
            relabeled.append({**it, "id": nid})
            if it["id"] in scores:
                sc[nid] = scores[it["id"]]
        v = hits_fn(relabeled, sc)[0]
        if v == v:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def calibration_items(which):
    out = []
    if "gold" in which:
        out += gold_items()
    if "ab" in which:
        out += ab_items()
    if "review" in which:
        out += review_items()
    return out


def calibrate(args):
    items = calibration_items(args.sets.split(","))
    print(f"{len(items)} items ({collections.Counter(i['kind'] for i in items)})", flush=True)
    if args.limit:
        items = items[:args.limit]
    global LOCAL_URL, LOCAL_JSON
    LOCAL_URL = args.local_url
    LOCAL_JSON = json.loads(args.local_json) if args.local_json else {}
    # Local-only runs need no OpenRouter key.
    session = None if all(m.startswith("local:") for m in args.models.split(",")) else session_from(args.env)
    total = 0.0
    for model in args.models.split(","):
        scores, usage = grade_items(items, model, session, args.reasoning, args.workers, args.max_tokens,
                                    budget=args.budget - total)
        total += usage.get("cost", 0)
        line = summarize(items, scores)
        print(f"{model}{' (reasoning ' + args.reasoning + ')' if args.reasoning else ''}: {line} | "
              f"new calls {usage['calls']}, cached {usage['cached_calls']}, unparsable {usage['unparsable']}, "
              f"cost ${usage.get('cost', 0):.4f}, reasoning tokens {usage.get('reasoning_tokens', 0)}, "
              f"cached prompt tokens {usage.get('cached_tokens', 0)}/{usage.get('prompt_tokens', 0)}"
              + (f", {usage.get('seconds', 0):.0f}s" if model.startswith("local:") else ""), flush=True)
        if total >= args.budget:
            print(f"budget ${args.budget} reached; stopping", flush=True)
            break
    print(f"spent this run ${total:.4f}")


def export_requests(args):
    """Write the calibration calls (same prompts and option order as calibrate) to a JSONL file, for a
    judge run somewhere else (Colab). Each line: raw (cache file stem, a hash of the item id; the ids
    themselves hold Discord message ids and stay here), order, system, user, n."""
    items = calibration_items(args.sets.split(","))
    if args.limit:
        items = items[:args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            order = order_for(item["id"], len(item["options"]))
            fh.write(json.dumps({"raw": hashlib.sha1(item["id"].encode()).hexdigest()[:16],
                                 "order": order, "n": len(order), "system": auto.RUBRIC,
                                 "user": prompt_for(item, order)}, ensure_ascii=False) + "\n")
    print(f"{len(items)} requests -> {args.out}")


def import_results(args):
    """Copy judge answers made elsewhere (one JSONL line per request: raw, order, text, usage) into the
    raw cache as raw/<name>/, where calibrate-report picks them up like any other judge."""
    ids = {hashlib.sha1(i["id"].encode()).hexdigest()[:16]: i["id"]
           for i in calibration_items(["gold", "ab", "review"])}
    dest = OUT / "raw" / args.name
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    for line in args.results.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        path = dest / (r["raw"] + ".json")
        path.write_text(json.dumps({"sha": "imported", "model": args.name, "id": ids.get(r["raw"]), "order": r["order"],
                                    "text": r["text"], "usage": r.get("usage", {})}, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        n += 1
    print(f"imported {n} answers -> {dest}")


def summarize(items, scores):
    gold = [i for i in items if i["kind"] == "gold"]
    ab = [i for i in items if i["kind"] == "ab"]
    rev = [i for i in items if i["kind"] == "review"]
    parts = []
    if gold:
        g, gn = pair_agreement(gold, scores)
        m, mn = pair_agreement(gold, scores, model_only=True)
        parts.append(f"gold pairs {g:.3f} (n {gn}), model-only {m:.3f} (n {mn})")
    for name, sub in (("ab", ab), ("review", rev)):
        if sub:
            a, an, b, bn = vote_agreement(sub, scores)
            parts.append(f"{name} {a:.3f} (n {an}), both-bad caught {b:.2f} (n {bn})")
    graded = sum(1 for i in items if i["id"] in scores)
    parts.append(f"graded {graded}/{len(items)}")
    return "; ".join(parts)


def calibrate_report(args):
    items = calibration_items(args.sets.split(","))
    rows = [("shorter reply wins (floor)", shorter_rule(items))]
    for d in sorted((OUT / "raw").glob("*")):
        scores = {}
        by_hash = {hashlib.sha1(i["id"].encode()).hexdigest()[:16]: i for i in items}
        for f in d.glob("*.json"):
            saved = json.loads(f.read_text(encoding="utf-8"))
            it = by_hash.get(f.stem)
            if not it:
                continue
            got = parse_scores(saved["text"], len(saved["order"]))
            if got is not None and len(saved["order"]) == len(it["options"]):
                by = dict(zip(saved["order"], got))
                scores[it["id"]] = [by[k] for k in range(len(it["options"]))]
        if scores:
            rows.append((d.name, scores))
    results = {}
    for name, scores in rows:
        gold = [i for i in items if i["kind"] == "gold"]
        votes = [i for i in items if i["kind"] in ("ab", "review")]
        g = pair_agreement(gold, scores)
        m = pair_agreement(gold, scores, model_only=True)
        v = vote_agreement(votes, scores)
        gi = interval(pair_agreement, gold, scores) if args.intervals else (float("nan"),) * 2
        results[name] = {"gold_pairs": g, "gold_model_only": m, "votes": v[:2], "both_bad_caught": v[2:],
                         "gold_interval": gi}
        print(f"{name:42s} gold {g[0]:.3f} [{gi[0]:.3f}, {gi[1]:.3f}]  model-only {m[0]:.3f}  "
              f"votes {v[0]:.3f} (n {v[1]})  both-bad caught {v[2]:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- comparing chat models

SCORECARD = j.PRIVATE / "scorecard_v1"
# Chosen from calibration (2026-11-20): Gemini 3.8 Flash agreed with AJ most; the three cheap
# judges together come close. The panel score is the mean of the four.
PANEL = (("google/gemini-3.8-flash", "low", 3000), ("deepseek/deepseek-v4-flash-0731", None, 300),
         ("tencent/hy4-flash", None, 300), ("xiaomi/mimo-v2.6-flash", None, 300))
PASS = 2.5  # a reply "passes" when the panel's mean grade is at least this (most judges said 3)


def compare_items(names: list[str], per_call: int) -> list[dict]:
    """The scorecard's 300 held-out reply moments; each model wrote 4 samples per moment (saved by
    lm_scorecard.py). Call k grades samples [k*per_call, (k+1)*per_call) of every model plus the
    real reply, so each call holds len(names)*per_call + 1 replies."""
    prompts = {r["id"]: r for r in j.read_jsonl(SCORECARD / "items" / "gen.jsonl")}
    gens = {}
    for name in names:
        rows = json.loads((SCORECARD / "scores" / f"{name}.json").read_text(encoding="utf-8"))["gen"]
        gens[name] = {r["id"]: [s["text"] for s in r["samples"]] for r in rows}
    items = []
    for pid, p in sorted(prompts.items()):
        if not all(pid in gens[n] for n in names):
            continue
        samples = min(len(gens[n][pid]) for n in names)
        for k in range(samples // per_call):
            opts = [{"text": p["real"], "who": "real"}]
            for n in names:
                for s in gens[n][pid][k * per_call:(k + 1) * per_call]:
                    opts.append({"text": s or "", "who": n})
            items.append({"id": f"cmp:{pid}:{k}", "prompt": pid, "kind": "compare", "context": p["context"],
                          "parent": p["parent"], "speaker": p["speaker"], "re": p["re"], "options": opts})
    return items


def boot(values_by_prompt: dict, reps=2000, seed=11):
    """95% interval of the mean over prompts, resampling prompts."""
    keys = list(values_by_prompt)
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        vals = [x for _ in keys for x in values_by_prompt[keys[rng.randrange(len(keys))]]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def compare(args):
    names = args.models.split(",")
    items = compare_items(names, args.per_call)
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} calls per judge, {len(items[0]['options'])} replies each", flush=True)
    session = session_from(args.env)
    total, per_judge = 0.0, {}
    for model, reasoning, max_tokens in PANEL:
        scores, usage = grade_items(items, model, session, reasoning, args.workers, max_tokens, tag="_cmp",
                                    budget=args.budget - total)
        total += usage.get("cost", 0)
        per_judge[model] = scores
        print(f"  {model}: graded {len(scores)}/{len(items)}, unparsable {usage['unparsable']}, "
              f"new calls {usage['calls']}, cost ${usage.get('cost', 0):.4f}", flush=True)
    print(f"spent this run ${total:.4f}", flush=True)
    report = compare_report(items, per_judge, names)
    out = OUT / "compare" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (out / "report.md").write_text(report["markdown"], encoding="utf-8")
    print(report["markdown"])


def compare_report(items, per_judge, names):
    who = ["real"] + names
    panel = {}
    for it in items:
        got = [per_judge[m][it["id"]] for m in per_judge if it["id"] in per_judge[m]]
        if len(got) == len(per_judge):  # only calls every judge graded, so all models face the same judges
            panel[it["id"]] = [sum(x) / len(got) for x in zip(*got)]
    rows, by_model = {}, {}
    for w in who:
        grades, passes = collections.defaultdict(list), collections.defaultdict(list)
        for it in items:
            s = panel.get(it["id"])
            if s is None:
                continue
            for o, x in zip(it["options"], s):
                if o["who"] == w:
                    grades[it["prompt"]].append(x)
                    passes[it["prompt"]].append(float(x >= PASS))
        n = sum(len(v) for v in grades.values())
        mean = sum(sum(v) for v in grades.values()) / n
        pr = sum(sum(v) for v in passes.values()) / n
        by_model[w] = (grades, passes)
        rows[w] = {"replies": n, "prompts": len(grades), "mean_grade": mean, "mean_interval": boot(grades),
                   "pass_rate": pr, "pass_interval": boot(passes),
                   "per_judge_mean": {m: judge_mean(items, per_judge[m], w) for m in per_judge}}
    pairs = {}
    for a in names:
        for b in names:
            if a >= b:
                continue
            entry = {}
            for key, part in (("pass_rate_diff", 1), ("mean_grade_diff", 0)):
                A, B = by_model[a][part], by_model[b][part]
                diff = {p: [sum(A[p]) / len(A[p]) - sum(B[p]) / len(B[p])] for p in A if p in B}
                entry[key] = sum(v[0] for v in diff.values()) / len(diff)
                entry[key.replace("diff", "interval")] = boot(diff)
                entry["prompts"] = len(diff)
            pairs[f"{a} - {b}"] = entry
    md = ["# Automatic reply comparison", "",
          f"Judges: {', '.join(m for m in per_judge)} (panel = mean grade, 0-3). A reply passes at panel grade >= {PASS}.",
          f"{len(panel)} calls graded by every judge; prompts are the scorecard's held-out reply moments; "
          "intervals are 95% from resampling prompts.", "",
          "| replies by | replies | mean grade | pass rate | " + " | ".join(m.split("/")[1] for m in per_judge) + " |",
          "|---|---|---|---|" + "---|" * len(per_judge)]
    for w, r in rows.items():
        md.append(f"| {w} | {r['replies']} | {r['mean_grade']:.2f} [{r['mean_interval'][0]:.2f}, {r['mean_interval'][1]:.2f}] | "
                  f"{r['pass_rate']:.1%} [{r['pass_interval'][0]:.1%}, {r['pass_interval'][1]:.1%}] | "
                  + " | ".join(f"{r['per_judge_mean'][m]:.2f}" for m in per_judge) + " |")
    md += ["", "Head to head on the same prompts (difference, 95% interval; 'clear' = interval excludes 0):", ""]
    for k, v in pairs.items():
        g, gi, p_, pi = v["mean_grade_diff"], v["mean_grade_interval"], v["pass_rate_diff"], v["pass_rate_interval"]
        sig = lambda lo, hi: "clear" if lo > 0 or hi < 0 else "not clear"
        md.append(f"- {k}: mean grade {g:+.2f} [{gi[0]:+.2f}, {gi[1]:+.2f}] ({sig(*gi)}); "
                  f"pass rate {p_:+.1%} [{pi[0]:+.1%}, {pi[1]:+.1%}] ({sig(*pi)})")
    return {"rows": rows, "pairs": pairs, "markdown": "\n".join(md) + "\n"}


def judge_mean(items, scores, w):
    vals = [x for it in items if it["id"] in scores for o, x in zip(it["options"], scores[it["id"]]) if o["who"] == w]
    return sum(vals) / len(vals) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("compare")
    m.add_argument("--models", required=True, help="scorecard checkpoint names, e.g. spin1,stray_mk1,deep_stray")
    m.add_argument("--name", required=True)
    m.add_argument("--per-call", type=int, default=2, help="samples per model in one call")
    m.add_argument("--workers", type=int, default=8)
    m.add_argument("--budget", type=float, default=0.9)
    m.add_argument("--limit", type=int, default=0, help="first N calls only (pilot)")
    m.add_argument("--env", type=Path, default=j.PRIVATE / "openrouter.env")
    c = sub.add_parser("calibrate")
    c.add_argument("--models", required=True)
    c.add_argument("--sets", default="gold,ab")
    c.add_argument("--reasoning", choices=["low"], default=None)
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--max-tokens", type=int, default=300, help="raise for thinking models (hidden tokens count)")
    c.add_argument("--budget", type=float, default=0.5, help="dollars; no new calls once spent this run")
    c.add_argument("--env", type=Path, default=j.PRIVATE / "openrouter.env")
    c.add_argument("--limit", type=int, default=0, help="first N items only (smoke test)")
    c.add_argument("--local-url", default=LOCAL_URL, help="llama-server endpoint for local:NAME models")
    c.add_argument("--local-json", default="", help='extra request fields for local models, e.g. '
                   '\'{"chat_template_kwargs": {"reasoning_effort": "low"}}\'')
    r = sub.add_parser("calibrate-report")
    r.add_argument("--sets", default="gold,ab,review")
    r.add_argument("--intervals", action="store_true")
    e = sub.add_parser("export-requests", help="calibration calls as JSONL, for a judge run elsewhere")
    e.add_argument("--sets", default="gold,ab")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--limit", type=int, default=0)
    i = sub.add_parser("import-results", help="answers from a judge run elsewhere, into the raw cache")
    i.add_argument("--name", required=True, help="raw cache folder, e.g. colab_inkling2mini")
    i.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    {"calibrate": calibrate, "calibrate-report": calibrate_report, "compare": compare,
     "export-requests": export_requests, "import-results": import_results}[args.cmd](args)


if __name__ == "__main__":
    main()
