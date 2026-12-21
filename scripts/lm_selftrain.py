"""Self-training round: sample many replies from the prototype, grade them, keep the good ones.

Local research only. Data stays in cache/tomcat_lm/selftrain/<round>/, apart from the
training and evaluation splits; folding it into a training run is a separate, explicit step.

  prompts   real reply-button events from training-split sessions (not sessions used by
            the judge set in judge/items.jsonl; no replies to a photo, which judges can't see).
  generate  the prototype writes --n replies per prompt in one batch (lm_sample.generate_replies).
            Unfinished/unsendable/empty replies are dropped, duplicates are merged with a count.
            Progress and sample replies stream to the console and to generate.log.
  grade     each prompt's unique replies plus the real member reply (hidden, as an anchor) are
            graded 0-3 by outside judges with the lm_judge_auto rubric. Passes: Gemini twice
            (different order each time, for test-retest) and DeepSeek once. OpenRouter with
            provider data_collection=deny; responses cached per prompt, so reruns cost nothing.
  report    trust checks (real-reply grade and rank, test-retest, judge agreement, generic-reply
            share) and the round's data: train.jsonl (kept replies, weight 1/kept per prompt)
            and rejected.jsonl (replies every pass graded 0-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_selftrain.py prompts
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_selftrain.py generate
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_selftrain.py grade --limit 40
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_selftrain.py report
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j

PROTOTYPE = j.PRIVATE / "prototype_v2" / "model.pt"
PASSES = {  # name -> (OpenRouter model, shuffle seed, reasoning: None = model default, "low", "off")
    "gemini_a": ("google/gemini-3.1-flash-lite", 1, None),
    "gemini_b": ("google/gemini-3.1-flash-lite", 2, None),
    # Round 1 ran DeepSeek at "low", which turns reasoning ON (~2,300 hidden tokens a call, 58%
    # of that round's bill). Its default is no reasoning; "off" asks for that explicitly.
    "deepseek": ("deepseek/deepseek-v4-flash", 3, "off"),
}


def with_reasoning(session, mode):
    """Every request from this session carries the reasoning setting (set before any threads)."""
    if mode is None:
        return session
    setting = {"low": {"effort": "low"}, "off": {"enabled": False}}[mode]
    original = session.post
    session.post = lambda url, json=None, **kw: original(url, json={**json, "reasoning": setting}, **kw)
    return session
KEEP_SUM = 8      # kept: every pass graded, total >= 8 of 9 (all 3s, or a single 2)
REJECT_MAX = 1    # rejected: every pass graded 0 or 1
ONE_TWO_WEIGHT = 0.5  # weight of a kept reply with one pass at 2 (all-3 replies weigh 1)
WORDS = re.compile(r"[A-Za-z0-9']+")


def round_dir(name: str) -> Path:
    return j.PRIVATE / "selftrain" / name


def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def photo_parent(item: dict) -> bool:
    parent = item["context"][item["parent"]]
    return bool(parent.get("photo") or parent.get("img"))


def make_prompts(args) -> None:
    used = {it["id"].rsplit(":", 1)[0] for it in j.read_jsonl(j.JUDGE / "items.jsonl")}
    for other in (j.PRIVATE / "selftrain").glob("*/prompts.jsonl"):  # earlier rounds: fresh sessions only
        if other.parent.name != args.round:
            used |= {it["id"].rsplit(":", 1)[0] for it in j.read_jsonl(other)}
    sessions = [s for s in j.read_jsonl(j.CORPUS / "sessions.jsonl") if s["id"] not in used]
    pool = j.candidates(sessions, args.count * 2, args.seed, split=args.split)  # extra, for the photo filter and the cap
    eligible = [item for item in pool if not photo_parent(item)]
    available = collections.Counter(item["channel"] for item in eligible)
    count = min(args.count, len(eligible))
    while count and sum(min(n, max(1, int(count * j.CHANNEL_CAP))) for n in available.values()) < count:
        count -= 1
    cap, per_channel, items = max(1, int(count * j.CHANNEL_CAP)), collections.Counter(), []
    for it in pool:
        if len(items) < count and not photo_parent(it) and per_channel[it["channel"]] < cap:
            per_channel[it["channel"]] += 1
            items.append(it)
    out = round_dir(args.round)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "prompts.jsonl", items)
    (out / "prompt_manifest.json").write_text(
        json.dumps({"split": args.split, "seed": args.seed, "count": len(items)}, indent=2) + "\n",
        encoding="utf-8")
    channels = collections.Counter(it["channel"] for it in items)
    print(f"{len(items)} prompts ({len(pool) - len(items)} dropped or spare) from {len(channels)} channels;"
          f" top: {channels.most_common(5)}")


def opener_tokens(item: dict) -> list[str]:
    """What starts the reply: "<s3> <re> <s1>" for a Discord reply, just "<s3>" for a message that isn't one
    (lm_style_corpus.py rows: most of the four's messages don't use the reply button)."""
    if item.get("re"):
        return [f"<s{item['speaker']}>", "<re>", f"<s{item['re']}>"]
    return [f"<s{item['speaker']}>"]


def reply_text(tokenizer, opener: list[str], tokens: list[str]) -> str:
    import lm_sample
    lines = lm_sample.render(tokenizer, opener + tokens)
    if not lines or ": " not in lines[0]:
        return ""
    return lines[0].split(": ", 1)[1].replace("  [cut off]", "").strip()


def generate(args) -> None:
    import torch
    import lm_sample
    from lm_tokenizer import Tokenizer

    out = round_dir(args.round)
    prompts = j.read_jsonl(out / "prompts.jsonl")
    part, parts = (int(x) for x in args.shard.split("/"))
    prompts = prompts[part::parts]  # several processes can share the GPU, each with its own files
    suffix = "" if parts == 1 else f".s{part}"
    path, log_path = out / f"candidates{suffix}.jsonl", out / f"generate{suffix}.log"
    done = {r["id"] for r in j.read_jsonl(path)} if path.exists() else set()
    tokenizer = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    model, _ = lm_sample.load_model(Path(args.checkpoint), tokenizer, device)
    banned = lm_sample.banned_ids(tokenizer)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    todo = [p for p in prompts if p["id"] not in done]
    log = log_path.open("a", encoding="utf-8")

    def say(text=""):
        print(text, flush=True)
        log.write(text + "\n")
        log.flush()

    say(f"\n=== {time.strftime('%I:%M %p').lstrip('0')}: {len(done)} prompts done, {len(todo)} to go,"
        f" {args.n} replies each from {args.checkpoint}")
    totals = collections.Counter()
    start = time.perf_counter()
    with path.open("a", encoding="utf-8") as fh:
        for k, item in enumerate(todo, 1):
            session = {"year": item["year"], "channel": item["channel"], "msgs": item["context"]}
            opener = opener_tokens(item)
            prefix = tokenizer.session_tokens(session, tags=True)[:-1] + opener
            with torch.inference_mode():
                rows = lm_sample.generate_replies(model, tokenizer, prefix, args.n, args.max_tokens,
                                                  args.temperature, args.top_p, banned, generator)
            unique, real = {}, item["real"].strip().lower()
            for tokens in rows:
                totals["sampled"] += 1
                if tokens is None:
                    totals["dropped"] += 1
                    continue
                text = reply_text(tokenizer, opener, tokens)
                if not text:
                    totals["empty"] += 1
                    continue
                key = text.lower()
                totals["copied real"] += key == real
                if key in unique:
                    unique[key]["count"] += 1
                else:
                    unique[key] = {"text": text, "tokens": tokens, "count": 1}
            cands = list(unique.values())
            totals["unique"] += len(cands)
            fh.write(json.dumps({"id": item["id"], "candidates": cands}, ensure_ascii=False) + "\n")
            fh.flush()
            if k % args.every == 0 or k == len(todo):
                rate = totals["sampled"] / (time.perf_counter() - start)
                left = (len(todo) - k) * args.n / max(rate, 1e-9)
                say(f"\n[{len(done) + k}/{len(prompts)}] {rate:.0f} replies/s, ~{left / 60:.0f} min left;"
                    f" unique {totals['unique'] / k:.1f}/{args.n} per prompt, dropped {totals['dropped']},"
                    f" empty {totals['empty']}, copied the real reply {totals['copied real']}")
                parent = item["context"][item["parent"]]
                say(f"  #{item['channel']} {item['year']}  s{parent['s']}: {j.one_line(parent['text'])[:150]}")
                say(f"  real s{item['speaker']}: {j.one_line(item['real'])[:150]}")
                for c in sorted(cands, key=lambda c: -c["count"])[: args.show]:
                    times = f" (x{c['count']})" if c["count"] > 1 else ""
                    say(f"    - {j.one_line(c['text'])[:150]}{times}")
    say(f"\ndone: {dict(totals)}")


def load_candidates(out: Path) -> dict[str, list[dict]]:
    """prompt id -> its candidates, without replies that carry a photo or image (judges can't see them)."""
    found = {r["id"]: [c for c in r["candidates"] if not {"<photo>", "<img>"} & set(c["tokens"])]
             for path in sorted(out.glob("candidates*.jsonl")) for r in j.read_jsonl(path)}
    # prompt order, whichever shard wrote it, so grading's per-index response cache lines up
    return {p["id"]: found[p["id"]] for p in j.read_jsonl(out / "prompts.jsonl") if p["id"] in found}


def short(text: str) -> bool:
    return len(WORDS.findall(text)) <= 2


def real_short_share() -> float:
    """How often real members' reply-button replies are 2 words or fewer (training split, as candidates())."""
    n = s = 0
    for session in j.read_jsonl(j.CORPUS / "sessions.jsonl"):
        if session.get("split") != "train" or "bot" in session["channel"]:
            continue
        for m in session["msgs"]:
            if m.get("re") and m["re"] != m["s"] and not j.unsuitable(m["text"]) and WORDS.search(m["text"]):
                n += 1
                s += short(m["text"])
    return s / n


def options_for(item: dict, cands: list[dict], seed: int) -> list[int]:
    """Order in which a pass sees the options: candidate indices, plus -1 for the real reply."""
    order = list(range(len(cands))) + [-1]
    random.Random(f"{item['id']}|{seed}").shuffle(order)
    return order


def grade_prompt(item: dict, cands: list[dict], order: list[int]) -> str:
    import lm_judge_auto as auto
    options = [{"text": item["real"] if k < 0 else cands[k]["text"]} for k in order]
    return auto.llm_prompt({**item, "options": options})


def grade(args) -> None:
    import lm_cat_facts_agents as agents
    import lm_judge_auto as auto

    out = round_dir(args.round)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    rows = [{"id": i, "candidates": c} for i, c in load_candidates(out).items() if c][: args.limit or None]
    path = out / f"grades{args.tag}.json"  # a --tag keeps side experiments apart from the round's grades
    grades = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in args.passes.split(","):
        model, seed, mode = PASSES[name]
        mode = args.reasoning or mode
        raw = out / "raw" / f"{name}{args.tag}"
        raw.mkdir(parents=True, exist_ok=True)
        orders = [options_for(prompts[r["id"]], r["candidates"], seed) for r in rows]
        jobs = [(raw / f"{k:04d}.json", grade_prompt(prompts[r["id"]], r["candidates"], o))
                for k, (r, o) in enumerate(zip(rows, orders))]
        session = with_reasoning(agents.session_from(args.env), mode)
        print(f"{name}: {model} (reasoning {mode or 'default'}), {len(jobs)} prompts, "
              f"{sum(len(o) for o in orders)} options", flush=True)
        texts = agents.run_calls(jobs, model, auto.RUBRIC, session, args.workers, args.max_tokens)
        bad = 0
        for r, order, text in zip(rows, orders, texts):
            got = next((o["scores"] for o in agents.json_lines(text) if isinstance(o, dict)
                        and isinstance(o.get("scores"), list)), None)
            if got is None or len(got) != len(order) or not all(isinstance(s, (int, float)) for s in got):
                bad += 1
                continue
            by_index = dict(zip(order, (float(s) for s in got)))
            grades.setdefault(r["id"], {})[name] = {
                "candidates": [by_index[k] for k in range(len(r["candidates"]))], "real": by_index[-1]}
        print(f"{name}: {len(rows) - bad} graded, {bad} unparsable", flush=True)
        path.write_text(json.dumps(grades) + "\n", encoding="utf-8")


def agreement(a: list[float], b: list[float]) -> tuple[float, float]:
    pairs = list(zip(a, b))
    return (sum(x == y for x, y in pairs) / len(pairs), sum(abs(x - y) <= 1 for x, y in pairs) / len(pairs))


def report(args) -> None:
    out = round_dir(args.round)
    manifest = out / "prompt_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8"))["split"] != "train":
        raise SystemExit("This round uses held-out prompts. Report cannot export them as training data.")
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    cands = load_candidates(out)
    grades = json.loads((out / "grades.json").read_text(encoding="utf-8"))
    names = [n for n in PASSES if any(n in g for g in grades.values())]
    full = {i: g for i, g in grades.items() if all(n in g for n in names)
            and len(g[names[0]]["candidates"]) == len(cands.get(i, []))}  # graded on the current candidate list
    print(f"passes {names}; {len(full)} prompts graded by every pass (of {len(grades)} with any grade)\n")

    print("Real member reply (hidden among the model's replies):")
    for n in names:
        real = [g[n]["real"] for g in full.values()]
        first = chance = 0.0
        for g in full.values():
            scores = g[n]["candidates"] + [g[n]["real"]]
            tied = [k for k, s in enumerate(scores) if s == max(scores)]
            first += (len(scores) - 1 in tied) / len(tied)
            chance += 1 / len(scores)
        model = [s for g in full.values() for s in g[n]["candidates"]]
        print(f"  {n:9s} real mean {sum(real) / len(real):.2f} (graded 3: {sum(r == 3 for r in real) / len(real):.0%})"
              f"   model mean {sum(model) / len(model):.2f}   real ranked first {first / len(full):.0%}"
              f" (chance {chance / len(full):.0%})")

    print("\nJudge consistency, per option (exact / within 1):")
    flat = {n: [s for g in full.values() for s in g[n]["candidates"] + [g[n]["real"]]] for n in names}
    for a, b in [("gemini_a", "gemini_b"), ("gemini_a", "deepseek"), ("gemini_b", "deepseek")]:
        if a in flat and b in flat:
            exact, near = agreement(flat[a], flat[b])
            print(f"  {a} vs {b}: {exact:.0%} / {near:.0%}")

    kept, rejected, per_prompt, by_count = [], [], collections.Counter(), collections.defaultdict(list)
    for i, g in full.items():
        item, rows = prompts[i], cands[i]
        good = []
        for k, c in enumerate(rows):
            scores = [g[n]["candidates"][k] for n in names]
            by_count[min(c["count"], 4)].append(sum(scores) / len(scores))
            if sum(scores) >= KEEP_SUM * len(names) / 3 and min(scores) >= 2:
                good.append((c, scores))
            elif max(scores) <= REJECT_MAX:
                rejected.append({"id": i, "text": c["text"], "tokens": c["tokens"], "grades": scores})
        per_prompt[len(good)] += 1
        for c, scores in good:
            kept.append({"id": i, "channel": item["channel"], "year": item["year"], "context": item["context"],
                         "speaker": item["speaker"], "re": item["re"], "text": c["text"], "tokens": c["tokens"],
                         "count": c["count"], "grades": scores,
                         # a single 2 among the passes: half weight (blind Claude check, round 1:
                         # 73% of those judged good vs 88% of all-3s)
                         "weight": (1.0 if min(scores) == 3 else ONE_TWO_WEIGHT) / len(good)})

    n_cands = sum(len(cands[i]) for i in full)
    print(f"\nKept {len(kept)} of {n_cands} unique replies ({len(kept) / n_cands:.0%}); rejected {len(rejected)}"
          f" ({len(rejected) / n_cands:.0%}). Prompts with at least one kept reply:"
          f" {sum(v for k, v in per_prompt.items() if k) / len(full):.0%}")
    print("  kept replies per prompt: " + ", ".join(f"{k}: {per_prompt[k]}" for k in sorted(per_prompt)))
    print("  mean grade by how often the model sampled the reply: "
          + ", ".join(f"{'4+' if k == 4 else k}x {sum(v) / len(v):.2f} (n={len(v)})" for k, v in sorted(by_count.items())))
    # Short reactions ("lol", "yes") pass the judges easily. Left alone they'd teach the model
    # that a one-word answer is always safe, so scale their weight down to the share short
    # replies have among real members' replies.
    target = real_short_share()
    brief = [r for r in kept if short(r["text"])]
    s_w, total = sum(r["weight"] for r in brief), sum(r["weight"] for r in kept)
    scale = min(1.0, target * (total - s_w) / ((1 - target) * s_w)) if s_w and total > s_w else 1.0
    for r in brief:
        r["weight"] *= scale
    print(f"  short (<= 2 words) replies: {len(brief) / len(kept):.0%} of kept, {s_w / total:.0%} of weight;"
          f" real members {target:.0%}, so their weight x{scale:.2f}"
          f" -> {s_w * scale / (total - s_w + s_w * scale):.0%}")
    common = collections.Counter(r["text"].lower() for r in kept).most_common(12)
    print(f"  most common kept texts: {common}")

    rng = random.Random(0)
    print("\nSample kept replies:")
    for r in rng.sample(kept, min(args.show, len(kept))):
        parent = r["context"][prompts[r["id"]]["parent"]]
        print(f"  s{parent['s']}: {j.one_line(parent['text'])[:110]}\n     -> {j.one_line(r['text'])[:110]}  {r['grades']}")
    print("\nSample rejected replies:")
    for r in rng.sample(rejected, min(args.show // 2, len(rejected))):
        parent = prompts[r["id"]]["context"][prompts[r["id"]]["parent"]]
        print(f"  s{parent['s']}: {j.one_line(parent['text'])[:110]}\n     -> {j.one_line(r['text'])[:110]}  {r['grades']}")
    write_jsonl(out / "train.jsonl", kept)
    write_jsonl(out / "rejected.jsonl", rejected)
    print(f"\nwrote {out / 'train.jsonl'} and {out / 'rejected.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", default="round1")
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split", choices=("train", "val"), default="train")
    g = sub.add_parser("generate")
    g.add_argument("--checkpoint", default=str(PROTOTYPE))
    g.add_argument("--n", type=int, default=16)
    g.add_argument("--max-tokens", type=int, default=60)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-p", type=float, default=0.9)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--device", default="cuda")
    g.add_argument("--shard", default="0/1", help="i/n: this process does prompts i, i+n, ...")
    g.add_argument("--every", type=int, default=10, help="print progress and samples every N prompts")
    g.add_argument("--show", type=int, default=5)
    r = sub.add_parser("grade")
    r.add_argument("--passes", default="gemini_a,gemini_b,deepseek")
    r.add_argument("--env", type=Path, default=j.PRIVATE / "openrouter.env")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--max-tokens", type=int, default=8000)
    r.add_argument("--tag", default="", help="suffix for grades/raw names, e.g. _off for a side test")
    r.add_argument("--reasoning", choices=["low", "off"], default=None, help="override every pass's setting")
    rp = sub.add_parser("report")
    rp.add_argument("--show", type=int, default=16)
    args = ap.parse_args()
    {"prompts": make_prompts, "generate": generate, "grade": grade, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
