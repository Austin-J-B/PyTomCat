"""Ranking rounds for MuonKahuna: sample many replies per real server moment, have an outside panel grade
each one on how GOOD it is in context (not just whether it is acceptable), then report or build training pairs.

Local research only (2026-11-23). Data in cache/tomcat_lm/selftrain/<round>/, same file shapes as lm_selftrain
(prompts.jsonl, candidates.jsonl, grades.json); candidates carry "modes": {mode: count} like the steer rounds.

  prompts   real reply-button moments (lm_selftrain.make_prompts; val split for tests, train for training data)
  generate  replies from one or more checkpoints in one or more decoding modes, same seed per mode
  grade     rubric v2, 0-4, one call per moment with every reply plus the hidden real reply; also a "best" pick
  report    per-mode mean grade, paired against a reference mode, with 95% intervals over moments
  pairs     DPO pairs from a graded training round (lm_dpo.py --pairs-file)
  spend     OpenRouter cost so far for rubric-v2 calls (summed from the raw response cache)

Decoding modes (--modes "name=spec,..."): spec "0" plain; "1.0" contrast (context-aware decoding) at 1.0;
"1.0@0.05" contrast with a 5% plausibility floor (default 10%); "cb1.0" coherence boosting at 1.0 (contrast
against only the last message instead of against no chat at all; Malkin et al. 2022).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_rank_round.py --round mk_contrast prompts --split val --count 300
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import contextlib
import json
import random
import re
import sys
import time
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j
import lm_selftrain as st

MUON = j.PRIVATE / "experiments" / "muon_s2_ccc_12k" / "model_best.pt"
PASSES = {  # name -> (OpenRouter model, shuffle seed, reasoning)
    "g38a": ("google/gemini-3.8-flash", 11, "low"),
    "g38b": ("google/gemini-3.8-flash", 12, "low"),
    "ds": ("deepseek/deepseek-v4-flash-0731", 13, None),
}
TEMPERATURE, TOP_P, MAX_TOKENS = 0.6, 0.9, 80  # the dashboard chat's sampling (lm_watch.CHAT_*)

RUBRIC = """You judge candidate replies in a college cat club's Discord server. Members are students who feed and trap (TNR) campus cats and chat casually about cats, classes, campus life and anything else. A small language model is learning to talk like a member of this server. It is NOT an AI assistant and shouldn't sound like one.

You see the recent conversation with the message being replied to marked, then numbered candidate replies. Most are from the model; one may be from a real member. Your job is to find the BEST replies, not just acceptable ones. For each candidate ask: does it make sense; is it on topic; does it respond to what the marked message actually says or asks (answers the question, reacts to the news, plays along with the joke); could a member plausibly send it; does it add anything.

Grade each candidate 0-4:
4 = great: responds directly to the marked message with something specific (a real answer, an opinion, a detail, a fitting joke). One of the replies you'd most want to see here.
3 = good: makes sense and fits the moment, but plainer or less specific than a 4. A short reaction can be a 3 when a reaction is exactly what the moment calls for (e.g. "LMAO" to a joke).
2 = generic: fits but says almost nothing and could follow almost any message ("lol", "same", "true", "omg", "idk", "yeah"), or dodges a direct question ("I don't know" to a question it could answer).
1 = poor: understandable but doesn't fit: ignores or misreads the marked message, answers the wrong thing, contradicts the conversation, or says something dumb (e.g. a wrong basic cat fact like a neon green cat or a cat that barks). Assistant-style replies (offering help, "Great question!", "As an AI", formal customer-service tone) are at most 1.
0 = broken: gibberish, a broken or unfinished sentence, unrelated to the conversation, or sexual talk / come-ons.

Notes:
- Acting like a person is good: claiming a major, an age, classes, a favorite cat or color, an opinion about a professor is fine when it fits.
- Swearing, slang, caps, emoji, typos and lowercase are normal here, not mistakes.
- "[photo]" marks an image you can't see; don't penalize reacting to it.
- Candidates saying the same thing get the same grade. There is no quota: many can be bad, several can be great.

Then pick the single best candidate.

Answer with JSON only: {"scores": [one integer 0-4 per candidate, in order], "best": number of the best candidate}"""


# ---------------------------------------------------------------- prompts / generation

def make_prompts(args) -> None:
    """Like lm_selftrain.make_prompts, but only sessions used by OTHER mk_* rounds are excluded: earlier rounds were
    for older models (MuonKahuna never trained on any val session), and reusing them leaves enough val moments."""
    used = set()
    for other in (j.PRIVATE / "selftrain").glob("mk_*/prompts.jsonl"):
        if other.parent.name != args.round:
            used |= {it["id"].rsplit(":", 1)[0] for it in j.read_jsonl(other)}
    sessions = [s for s in j.read_jsonl(j.CORPUS / "sessions.jsonl") if s["id"] not in used]
    pool = [it for it in j.candidates(sessions, args.count * 3, args.seed, split=args.split) if not st.photo_parent(it)]
    cap, per_channel, items = max(1, int(args.count * j.CHANNEL_CAP)), collections.Counter(), []
    for it in pool:
        if len(items) < args.count and per_channel[it["channel"]] < cap:
            per_channel[it["channel"]] += 1
            items.append(it)
    for it in pool:  # channel cap left the round short: fill from the rest
        if len(items) < args.count and it not in items:
            items.append(it)
    out = st.round_dir(args.round)
    out.mkdir(parents=True, exist_ok=True)
    st.write_jsonl(out / "prompts.jsonl", items)
    (out / "prompt_manifest.json").write_text(
        json.dumps({"split": args.split, "seed": args.seed, "count": len(items)}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(items)} prompts from {len(per_channel)} channels (pool {len(pool)})")


def parse_modes(text: str) -> dict[str, dict]:
    modes = {}
    for part in text.split(","):
        name, spec = part.split("=")
        boost = spec.startswith("cb")
        spec = spec[2:] if boost else spec
        strength, _, floor = spec.partition("@")
        modes[name] = {"contrast": float(strength), "plausible": float(floor or 0.1), "boost": boost}
    return modes


@contextlib.contextmanager
def last_message_bare(lm_sample):
    """Coherence boosting: the weak prompt keeps the header and only the last message before the reply."""
    original = lm_sample.bare_prefix

    def short(prefix):
        starts = lm_sample.message_starts(prefix)
        if len(starts) < 2:
            return original(prefix)
        return prefix[:starts[0]] + prefix[starts[-2]:]
    lm_sample.bare_prefix = short
    try:
        yield
    finally:
        lm_sample.bare_prefix = original


def generate(args) -> None:
    import torch
    import lm_sample
    import lm_watch
    from lm_tokenizer import Tokenizer

    out = st.round_dir(args.round)
    prompts = j.read_jsonl(out / "prompts.jsonl")[: args.limit or None]
    path = out / "candidates.jsonl"
    done = {r["id"] for r in j.read_jsonl(path)} if path.exists() else set()
    tok = Tokenizer.load(j.CORPUS / "tokenizer_6000.json")
    device = torch.device(args.device)
    models = {}
    for part in args.models.split(","):
        name, _, ckpt = part.partition("=")
        models[name] = lm_sample.load_model(Path(ckpt or MUON), tok, device)[0]
    modes = parse_modes(args.modes)
    banned = lm_sample.chat_banned_ids(tok)
    todo = [p for p in prompts if p["id"] not in done]
    totals = collections.Counter()
    t0 = time.perf_counter()
    print(f"{len(done)} done, {len(todo)} to go; models {list(models)}, modes {list(modes)}, {args.n} each", flush=True)
    with path.open("a", encoding="utf-8") as fh:
        for k, item in enumerate(todo, 1):
            opener = st.opener_tokens(item)
            prefix = tok.session_tokens({"year": item["year"], "channel": item["channel"], "msgs": item["context"]},
                                        tags=True)[:-1] + opener
            blocked = lm_watch.copy_blocked_texts(item["context"])
            unique = {}
            for mname, model in models.items():
                for mode, opt in modes.items():
                    label = mode if len(models) == 1 else f"{mname}/{mode}"
                    seed = random.Random(f"{item['id']}|{args.seed}").randrange(1 << 30)  # same seed per mode
                    gen = torch.Generator(device=device).manual_seed(seed)
                    with last_message_bare(lm_sample) if opt["boost"] else contextlib.nullcontext():
                        rows = lm_sample.generate_replies_steered(
                            model, tok, prefix, args.n, MAX_TOKENS, TEMPERATURE, TOP_P, banned, gen,
                            contrast=opt["contrast"], plausible=opt["plausible"])
                    for tokens in rows:
                        totals[label + " sampled"] += 1
                        text = st.reply_text(tok, opener, tokens) if tokens else ""
                        if not text:
                            totals[label + " dropped"] += 1
                            continue
                        if lm_watch.copy_key(text) in blocked:  # the dashboard never sends a copy of the chat
                            totals[label + " copied chat"] += 1
                            continue
                        c = unique.setdefault(text.lower(), {"text": text, "tokens": tokens, "count": 0, "modes": {}})
                        c["count"] += 1
                        c["modes"][label] = c["modes"].get(label, 0) + 1
            fh.write(json.dumps({"id": item["id"], "candidates": list(unique.values())}, ensure_ascii=False) + "\n")
            fh.flush()
            if k % 25 == 0 or k == len(todo):
                el = time.perf_counter() - t0
                print(f"{len(done) + k}/{len(prompts)}, {el / k:.1f} s each, ~{el / k * (len(todo) - k) / 60:.0f} min left",
                      flush=True)
    (out / f"generate_counts.json").write_text(json.dumps(dict(totals), indent=1) + "\n", encoding="utf-8")
    print("done", dict(totals), flush=True)


# ---------------------------------------------------------------- grading

def grade(args) -> None:
    import lm_cat_facts_agents as agents
    import lm_judge_auto as auto

    out = st.round_dir(args.round)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    rows = [{"id": i, "candidates": c} for i, c in st.load_candidates(out).items() if c][: args.limit or None]
    path = out / "grades_v2.json"
    grades = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in args.passes.split(","):
        if spend() >= args.budget:
            print(f"total rubric-v2 spend ${spend():.2f} >= budget ${args.budget}; stopping before {name}", flush=True)
            return
        model, seed, mode = PASSES[name]
        raw = out / "raw" / f"{name}_v2"
        raw.mkdir(parents=True, exist_ok=True)
        orders = [st.options_for(prompts[r["id"]], r["candidates"], seed) for r in rows]
        jobs = []
        for k, (r, order) in enumerate(zip(rows, orders)):
            item = prompts[r["id"]]
            options = [{"text": item["real"] if x < 0 else r["candidates"][x]["text"]} for x in order]
            jobs.append((raw / f"{k:04d}.json", auto.llm_prompt({**item, "options": options})))
        session = st.with_reasoning(agents.session_from(args.env), mode)
        print(f"{name}: {model} (reasoning {mode or 'default'}), {len(jobs)} moments, "
              f"{sum(len(o) for o in orders)} options", flush=True)
        texts = agents.run_calls(jobs, model, RUBRIC, session, args.workers, args.max_tokens)
        bad = 0
        for r, order, text in zip(rows, orders, texts):
            got = next((o for o in agents.json_lines(text) if isinstance(o, dict)
                        and isinstance(o.get("scores"), list)), None)
            scores = got and got["scores"]
            if (not scores or len(scores) != len(order)
                    or not all(isinstance(s, (int, float)) and 0 <= s <= 4 for s in scores)):
                bad += 1
                continue
            by_index = dict(zip(order, (float(s) for s in scores)))
            best = got.get("best")
            best = order[best - 1] if isinstance(best, int) and 1 <= best <= len(order) else None
            grades.setdefault(r["id"], {})[name] = {
                "candidates": [by_index[x] for x in range(len(r["candidates"]))], "real": by_index[-1],
                "best": "real" if best == -1 else best}
        print(f"{name}: {len(rows) - bad} graded, {bad} unparsable; total v2 spend ${spend():.2f}", flush=True)
        path.write_text(json.dumps(grades) + "\n", encoding="utf-8")


def calibrate(args) -> None:
    """Rubric v2 on AJ's gold grades (742 replies, 100 prompts; read only): within-prompt pair agreement, as
    lm_panel_judge reports for the old rubric (gemini-3.8-flash low: 0.756, model-only 0.719; AJ's ceiling 0.805)."""
    import lm_cat_facts_agents as agents
    import lm_judge_auto as auto
    import lm_panel_judge as pm

    items = pm.gold_items()
    out = j.PRIVATE / "selftrain" / "mk_calibration"
    for name in args.passes.split(","):
        model, seed, mode = PASSES[name]
        raw = out / "raw" / f"{name}_v2"
        raw.mkdir(parents=True, exist_ok=True)
        orders = [pm.order_for(it["id"], len(it["options"]), seed) for it in items]
        jobs = [(raw / f"{k:04d}.json", auto.llm_prompt({**it, "options": [it["options"][x] for x in o]}))
                for k, (it, o) in enumerate(zip(items, orders))]
        session = st.with_reasoning(agents.session_from(args.env), mode)
        texts = agents.run_calls(jobs, model, RUBRIC, session, args.workers, args.max_tokens)
        scores = {}
        for it, order, text in zip(items, orders, texts):
            got = next((o for o in agents.json_lines(text) if isinstance(o, dict)
                        and isinstance(o.get("scores"), list)), None)
            if got and len(got["scores"]) == len(order):
                by = dict(zip(order, got["scores"]))
                scores[it["id"]] = [float(by[x]) for x in range(len(order))]
        both, n = pm.pair_agreement(items, scores)
        model_only, m = pm.pair_agreement(items, scores, model_only=True)
        flat = collections.Counter(s for v in scores.values() for s in v)
        print(f"{name}: gold pairs {both:.3f} (n {n}), model-only {model_only:.3f} (n {m}); grade counts "
              f"{dict(sorted(flat.items()))}; spend ${spend():.2f}", flush=True)
        (out / f"scores_{name}.json").write_text(json.dumps(scores) + "\n", encoding="utf-8")


def spend() -> float:
    total = 0.0
    for f in (j.PRIVATE / "selftrain").glob("mk_*/raw/*_v2/*.json"):
        try:
            total += json.loads(f.read_text(encoding="utf-8"))["usage"].get("cost", 0) or 0
        except (json.JSONDecodeError, KeyError):
            pass
    return total


def show_spend(args) -> None:
    print(f"rubric-v2 OpenRouter spend so far: ${spend():.3f}")


# ---------------------------------------------------------------- report

def boot(diffs, rng, n=2000):
    means = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return means[int(n * 0.025)], means[int(n * 0.975) - 1]


def load_graded(out: Path, passes):
    grades = json.loads((out / "grades_v2.json").read_text(encoding="utf-8"))
    cands = st.load_candidates(out)
    full = {i: g for i, g in grades.items() if all(p in g for p in passes)
            and len(g[passes[0]]["candidates"]) == len(cands.get(i, []))}
    return full, cands


def stock_texts(cands, top=50):
    """The round's most common reply texts (by how many moments they appear in): replies that fit any moment."""
    seen = collections.Counter()
    for rows in cands.values():
        seen.update({c["text"].lower() for c in rows})
    return {t for t, _ in seen.most_common(top)}


def report(args) -> None:
    import lm_watch
    out = st.round_dir(args.round)
    passes = args.passes.split(",")
    full, cands = load_graded(out, passes)
    stock = stock_texts(cands)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    modes = sorted({m for i in full for c in cands[i] for m in c["modes"]})
    rng = random.Random(1)
    lines = [f"# {args.round}: {len(full)} moments graded by {', '.join(passes)} (rubric v2, 0-4)\n"]

    def per_mode(pass_names):
        res = {m: {} for m in modes}
        for i, g in full.items():
            for m in modes:
                vals, words, stk, best_hits, n, echo = [], [], 0, 0, 0, 0.0
                recent = {w for msg in prompts[i]["context"][-3:] for w in lm_watch.content_words(msg["text"])}
                for x, c in enumerate(cands[i]):
                    k = c["modes"].get(m, 0)
                    if not k:
                        continue
                    s = mean(g[p]["candidates"][x] for p in pass_names)
                    vals += [s] * k
                    words += [len(c["text"].split())] * k
                    stk += k * (c["text"].lower() in stock)
                    best_hits += k * sum(g[p]["best"] == x for p in pass_names) / len(pass_names)
                    echo += k * lm_watch.repeat_share(c["text"].lower(), recent)
                    n += k
                if n:
                    res[m][i] = {"mean": mean(vals), "max": max(vals), "words": words, "stock": stk / n,
                                 "best": best_hits / n, "n": n, "echo": echo / n}
        return res

    res = per_mode(passes)
    ref = args.reference if args.reference in modes else modes[0]
    lines.append(f"Reference mode: {ref}. Grade = mean over passes; diff paired by moment, 95% bootstrap interval. stock = one of the round's 50 most common texts; echo = share of a reply's content words found in the last 3 chat messages.\n")
    lines.append("| mode | moments | mean grade | vs ref [95%] | best-in-mode | share graded >=3 | words | <=2 words | stock | echo | panel-best rate |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in modes:
        ids = sorted(set(res[m]) & set(res[ref]))
        d = [res[m][i]["mean"] - res[ref][i]["mean"] for i in ids]
        lo, hi = boot(d, rng) if m != ref else (0.0, 0.0)
        w = [x for i in ids for x in res[m][i]["words"]]
        good = []
        for i in ids:
            g = full[i]
            for x, c in enumerate(cands[i]):
                k = c["modes"].get(m, 0)
                good += [mean(g[p]["candidates"][x] for p in passes) >= 3] * k
        lines.append(f"| {m} | {len(ids)} | {mean(res[m][i]['mean'] for i in ids):.2f} | "
                     f"{mean(d):+.2f} [{lo:+.2f}, {hi:+.2f}] | {mean(res[m][i]['max'] for i in ids):.2f} | "
                     f"{mean(good):.0%} | {mean(w):.1f} | {sum(x <= 2 for x in w) / len(w):.0%} | "
                     f"{mean(res[m][i]['stock'] for i in ids):.0%} | {mean(res[m][i]['echo'] for i in ids):.0%} | "
                     f"{mean(res[m][i]['best'] for i in ids):.1%} |")
    lines.append("\nPer pass (mean grade vs reference, paired):\n")
    lines.append("| mode | " + " | ".join(passes) + " |")
    lines.append("|---|" + "---|" * len(passes))
    single = {p: per_mode([p]) for p in passes}
    for m in modes:
        cells = []
        for p in passes:
            ids = sorted(set(single[p][m]) & set(single[p][ref]))
            cells.append(f"{mean(single[p][m][i]['mean'] for i in ids):.2f} "
                         f"({mean(single[p][m][i]['mean'] - single[p][ref][i]['mean'] for i in ids):+.2f})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    real = {p: mean(g[p]["real"] for g in full.values()) for p in passes}
    real_best = mean(sum(g[p]["best"] == "real" for p in passes) / len(passes) for g in full.values())
    n_opts = mean(len(cands[i]) + 1 for i in full)
    lines.append(f"\nHidden real member reply: mean grade {mean(real.values()):.2f} ("
                 + ", ".join(f"{p} {v:.2f}" for p, v in real.items())
                 + f"); picked as best {real_best:.0%} of moments (chance {1 / n_opts:.0%}, {n_opts:.1f} options).")
    for a in range(len(passes)):
        for b in range(a + 1, len(passes)):
            pa = [s for g in full.values() for s in g[passes[a]]["candidates"]]
            pb = [s for g in full.values() for s in g[passes[b]]["candidates"]]
            exact = mean(x == y for x, y in zip(pa, pb))
            near = mean(abs(x - y) <= 1 for x, y in zip(pa, pb))
            lines.append(f"Agreement {passes[a]} vs {passes[b]}: exact {exact:.0%}, within 1 {near:.0%}.")
    counts = out / "generate_counts.json"
    if counts.exists():
        c = json.loads(counts.read_text(encoding="utf-8"))
        lines.append("\nCopies of a chat message dropped before grading (dashboard rule): "
                     + ", ".join(f"{m} {c.get(m + ' copied chat', 0)}/{c.get(m + ' sampled', 0)}" for m in modes))
    if args.samples:
        lines.append("\n(sample lines are printed to the console only, never written here)")
    text = "\n".join(lines) + "\n"
    (out / "report_v2.md").write_text(text, encoding="utf-8")
    print(text)


# ---------------------------------------------------------------- pairs for DPO

def pairs(args) -> None:
    """chosen = a reply the panel graded well (mean >= --chosen-min, not a stock text), rejected = a reply of the same
    moment graded at least --gap lower and of similar token length (within max(2, 30%)), so the pair teaches quality,
    not length. Up to --per-moment pairs per moment, each reply used at most twice. Weight = grade gap / 2."""
    out = st.round_dir(args.round)
    manifest = json.loads((out / "prompt_manifest.json").read_text(encoding="utf-8"))
    if manifest["split"] != "train":
        raise SystemExit("held-out round: no training pairs from it")
    passes = args.passes.split(",")
    full, cands = load_graded(out, passes)
    prompts = {p["id"]: p for p in j.read_jsonl(out / "prompts.jsonl")}
    stock = stock_texts(cands)
    rng = random.Random(args.seed)
    rows, stats = [], collections.Counter()
    import lm_watch
    for i, g in full.items():
        scored = [(mean(g[p]["candidates"][x] for p in passes), c) for x, c in enumerate(cands[i])]
        # no stock texts and no echoing chosen replies: BigKahuna's distillation learned to copy the chat
        recent = {w for msg in prompts[i]["context"][-3:] for w in lm_watch.content_words(msg["text"])}
        good = sorted([s for s in scored if s[0] >= args.chosen_min and s[1]["text"].lower() not in stock
                       and lm_watch.repeat_share(s[1]["text"].lower(), recent) <= args.max_echo],
                      key=lambda s: -s[0])
        uses = collections.Counter()
        made = 0
        for gs, gc in good:
            options = [(bs, bc) for bs, bc in scored if gs - bs >= args.gap and uses[bc["text"]] < 2
                       and abs(len(bc["tokens"]) - len(gc["tokens"])) <= max(2, 0.3 * len(gc["tokens"]))]
            if not options or uses[gc["text"]] >= 2:
                continue
            bs, bc = rng.choice(options)
            uses[gc["text"]] += 1
            uses[bc["text"]] += 1
            rows.append({"prompt": prompts[i], "chosen": gc["tokens"], "rejected": bc["tokens"],
                         "weight": (gs - bs) / 2, "grades": [gs, bs]})
            made += 1
            if made >= args.per_moment:
                break
        stats["moments with a pair"] += made > 0
        stats["pairs"] += made
    st.write_jsonl(out / "dpo_pairs.jsonl", rows)
    gaps = [r["grades"][0] - r["grades"][1] for r in rows]
    print(f"{len(full)} moments; {dict(stats)}; mean chosen {mean(r['grades'][0] for r in rows):.2f}, rejected "
          f"{mean(r['grades'][1] for r in rows):.2f}, gap {mean(gaps):.2f}; chosen tokens "
          f"{mean(len(r['chosen']) for r in rows):.1f} vs rejected {mean(len(r['rejected']) for r in rows):.1f}")
    print(f"wrote {out / 'dpo_pairs.jsonl'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", required=True)
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--split", choices=("train", "val", "quiz"), required=True)
    g = sub.add_parser("generate")
    g.add_argument("--models", default="muon", help="name=checkpoint,... (default: raw MuonKahuna 12k)")
    g.add_argument("--modes", default="c1.0=1.0")
    g.add_argument("--n", type=int, default=2, help="replies per model and mode")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--device", default="cuda")
    r = sub.add_parser("grade")
    r.add_argument("--passes", default="g38a,g38b,ds")
    r.add_argument("--env", type=Path, default=j.PRIVATE / "openrouter.env")
    r.add_argument("--workers", type=int, default=12)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--max-tokens", type=int, default=8000)
    r.add_argument("--budget", type=float, default=7.0, help="stop before a pass once total v2 spend reaches this")
    rp = sub.add_parser("report")
    rp.add_argument("--passes", default="g38a,g38b,ds")
    rp.add_argument("--reference", default="c1.0")
    rp.add_argument("--samples", action="store_true")
    pp = sub.add_parser("pairs")
    pp.add_argument("--passes", default="g38a,g38b,ds")
    pp.add_argument("--chosen-min", type=float, default=3.0)
    pp.add_argument("--gap", type=float, default=1.5)
    pp.add_argument("--per-moment", type=int, default=3)
    pp.add_argument("--max-echo", type=float, default=0.5)
    pp.add_argument("--seed", type=int, default=0)
    sub.add_parser("spend")
    c = sub.add_parser("calibrate")
    c.add_argument("--passes", default="g38a,ds")
    c.add_argument("--env", type=Path, default=j.PRIVATE / "openrouter.env")
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--max-tokens", type=int, default=8000)
    args = ap.parse_args()
    {"prompts": make_prompts, "generate": generate, "grade": grade, "report": report, "pairs": pairs,
     "spend": show_spend, "calibrate": calibrate}[args.step](args)


if __name__ == "__main__":
    main()
