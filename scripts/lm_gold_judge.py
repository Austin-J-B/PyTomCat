"""Judge v1: learn AJ's Good/Meh/Bad gold grades from cheap reply features, CPU only.

  features  -> gold_review/judge_v1/features.jsonl  (one row per graded candidate)
  fit       -> gold_review/judge_v1/report.json, judge.json

Features: the chat model's log p(reply | context), the same with the parent message blanked
(PMI = how much the parent helps), surface features (length, caps, emoji, repeats, word overlap
with the parent and context) and the older reply judges' scores. The judge is an L2 logistic
regression on soft targets (Good 1, Meh 0.5, Bad 0).

Testing: the 70 unlocked prompts give prompt-grouped cross-validation (used to choose the
regularisation); the 30 locked prompts are scored once at the end. The question the numbers
answer: among one prompt's model samples, how often is the judge's top pick graded Good?
"""
import argparse
import json
import math
import random
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_judge as j

GOLD = j.PRIVATE / "gold_review"
OUT = GOLD / "judge_v1"
SCORE = {"good": 1.0, "meh": 0.5, "bad": 0.0}
MODEL_SOURCES = ("random", "reranked")
OLD_JUDGES = ("judge_r1", "judge_v2")
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
WORD = re.compile(r"[a-z0-9']+")
STOP = set("the a an and or but i you he she it we they is are was were be to of in on at for with that this "
           "so like just im it's i'm u ur my your me lol lmao yeah yes no not do did what".split())


def load(db=GOLD / "labels.sqlite3"):
    """Prompts and candidates with each candidate's latest grade."""
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    prompts = {r["prompt_id"]: dict(r) for r in c.execute("select * from prompts")}
    for p in prompts.values():
        p["context"] = json.loads(p["context_json"])
    grades = {}
    for r in c.execute("select candidate_id, grade from grades order by created_at, grade_id"):
        grades[r["candidate_id"]] = r["grade"]
    cands = []
    for r in c.execute("select * from candidates order by prompt_id, position"):
        if r["candidate_id"] in grades:
            row = dict(r)
            row["grade"] = grades[r["candidate_id"]]
            row["meta"] = json.loads(r["meta_json"] or "{}")
            cands.append(row)
    return prompts, cands


def item_of(p):
    return {"year": p["year"], "channel": p["channel"], "context": p["context"], "parent": p["parent"],
            "speaker": p["speaker"], "re": p["re"]}


def content(text):
    return {w for w in WORD.findall(text.lower()) if w not in STOP and len(w) > 2}


def surface(text, p):
    words = text.split()
    letters = [ch for ch in text if ch.isalpha()]
    runs = max((len(m.group(0)) for m in re.finditer(r"(.)\1*", text)), default=0)
    mine, parent = content(text), content(p["context"][p["parent"]]["text"])
    ctx = set().union(*(content(m["text"]) for m in p["context"]))
    toks = [w.lower() for w in words]
    return {
        "log_words": math.log1p(len(words)),
        "short": float(len(words) <= 2),
        "long": float(len(words) >= 6),
        "caps": sum(ch.isupper() for ch in letters) / len(letters) if letters else 0.0,
        "emoji": min(EMOJI.findall(text).__len__(), 5) / 5,
        "max_run": min(runs, 12) / 12,
        "exclaim": min(text.count("!"), 5) / 5,
        "asks": float("?" in text),
        "prompt_is_question": float(bool(p["is_question"])),
        "answers_question": float(bool(p["is_question"]) and "?" not in text and len(words) >= 2),
        "overlap_parent": len(mine & parent) / len(mine) if mine else 0.0,
        "overlap_context": len(mine & ctx) / len(mine) if mine else 0.0,
        "shares_parent_word": float(bool(mine & parent)),
        "repeat_words": 1 - len(set(toks)) / len(toks) if toks else 0.0,
    }


def features(args):
    import os
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch
    import lm_gold_prepare as gp
    import lm_reply_judge as rj
    torch.set_num_threads(args.threads)
    prompts, cands = load()
    sampler = gp.Sampler(Path(args.model), j.CORPUS / "tokenizer_6000.json", args.threads)
    tok = sampler.tok
    judges = {}
    for name in OLD_JUDGES:
        try:
            judges[name] = rj.load_judge(j.PRIVATE / "reply_judge" / f"{name}.pt", tok, sampler.device)
        except Exception as exc:  # an old judge that no longer loads is just left out
            print(f"skipping {name}: {exc}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    by_prompt = {}
    for c in cands:
        by_prompt.setdefault(c["prompt_id"], []).append(c)
    rows = []
    for n, (pid, cs) in enumerate(sorted(by_prompt.items()), 1):
        item = sampler.fits(item_of(prompts[pid])) or item_of(prompts[pid])
        replies = [rj.reply_tokens(tok, item, c["text"])[:gp.MAX_TOKENS] for c in cs]
        samples = [{"tokens": r} for r in replies]
        sampler.score(item, samples)
        old = {}
        for name, judge in judges.items():
            ex = []
            for r in replies:
                ids, s, e = rj.encode(tok, item, r, sampler.limit)
                ex.append({"ids": ids, "start": s, "end": e, "item": item, "reply": r})
            old[name] = rj.predict(judge, ex, sampler.device, tok.id["<pad>"], size=32)
        for k, (c, s) in enumerate(zip(cs, samples)):
            sc = s["scores"]
            f = {"mean_logp": sc["mean_logp"], "pmi": sc["pmi"], "sum_logp": sc["mean_logp"] * sc["tokens"] / 10,
                 "sum_pmi": sc["pmi"] * sc["tokens"] / 10, "log_tokens": math.log(sc["tokens"])}
            f.update(surface(c["text"], prompts[pid]))
            f.update({name: float(v[k]) for name, v in old.items()})
            rows.append({"candidate_id": c["candidate_id"], "prompt_id": pid, "source": c["source"],
                         "locked": int(prompts[pid]["locked_eval"]), "grade": c["grade"], "text": c["text"],
                         "rerank": c["meta"].get("scores", {}).get("rerank"), "f": f})
        print(f"{n}/{len(by_prompt)} prompts", flush=True)
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    (OUT / "features.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} candidates -> {OUT / 'features.jsonl'}")


# ---------- fitting ----------

def matrix(rows, names, mu=None, sd=None):
    x = np.array([[r["f"][k] for k in names] for r in rows], dtype=float)
    if mu is None:
        mu, sd = x.mean(0), x.std(0) + 1e-6
    return (x - mu) / sd, mu, sd


def fit_logistic(x, y, l2, w=None, iters=60):
    """Newton steps for L2 logistic regression with soft targets y in [0, 1]."""
    n, d = x.shape
    xb = np.hstack([x, np.ones((n, 1))])
    w = np.zeros(d + 1) if w is None else w
    reg = np.full(d + 1, l2)
    reg[-1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-xb @ w))
        g = xb.T @ (p - y) / n + reg * w
        h = (xb * (p * (1 - p))[:, None]).T @ xb / n + np.diag(reg) + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(h, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict(w, x):
    return np.hstack([x, np.ones((len(x), 1))]) @ w


def is_model(r):
    return any(s in r["source"] for s in MODEL_SOURCES)


def pick_stats(rows, score_of, rng=None):
    """Per prompt, the top-scored model sample's grade. Returns {prompt: (score, good)} plus the
    within-prompt ranking AUC over model samples with different grades."""
    by = {}
    for r in rows:
        if is_model(r):
            by.setdefault(r["prompt_id"], []).append(r)
    picks, wins, pairs = {}, 0.0, 0
    for pid, cs in by.items():
        s = [score_of(r) for r in cs]
        if rng is not None:
            top = rng.randrange(len(cs))
        else:
            top = max(range(len(cs)), key=lambda i: (s[i], -i))
        picks[pid] = (SCORE[cs[top]["grade"]], float(cs[top]["grade"] == "good"))
        for a in range(len(cs)):
            for b in range(len(cs)):
                if SCORE[cs[a]["grade"]] > SCORE[cs[b]["grade"]]:
                    pairs += 1
                    wins += 1.0 if s[a] > s[b] else 0.5 if s[a] == s[b] else 0.0
    return picks, (wins / pairs if pairs else float("nan"))


def random_pick(rows):
    """Expected grade of a uniformly random model sample per prompt (exact, not sampled)."""
    by = {}
    for r in rows:
        if is_model(r):
            by.setdefault(r["prompt_id"], []).append(r)
    return {pid: (sum(SCORE[c["grade"]] for c in cs) / len(cs), sum(c["grade"] == "good" for c in cs) / len(cs))
            for pid, cs in by.items()}


def summarise(picks, boot=2000, seed=0):
    ids = sorted(picks)
    good = np.array([picks[i][1] for i in ids])
    score = np.array([picks[i][0] for i in ids])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(boot, len(ids)))
    lo, hi = np.percentile(good[draws].mean(1), [2.5, 97.5])
    return {"prompts": len(ids), "good_rate": round(float(good.mean()), 3), "good_ci": [round(lo, 3), round(hi, 3)],
            "mean_score": round(float(score.mean()), 3)}


def paired(a, b, boot=2000, seed=1):
    """Bootstrap over prompts of the Good-rate difference a - b (same prompts)."""
    ids = sorted(set(a) & set(b))
    d = np.array([a[i][1] - b[i][1] for i in ids])
    draws = np.random.default_rng(seed).integers(0, len(ids), size=(boot, len(ids)))
    lo, hi = np.percentile(d[draws].mean(1), [2.5, 97.5])
    return {"diff": round(float(d.mean()), 3), "ci": [round(lo, 3), round(hi, 3)]}


def cv_scores(rows, names, l2, folds=10, repeats=5):
    """Out-of-fold judge scores for every row, prompts kept whole within folds."""
    pids = sorted({r["prompt_id"] for r in rows})
    out = {r["candidate_id"]: 0.0 for r in rows}
    for rep in range(repeats):
        order = pids[:]
        random.Random(rep).shuffle(order)
        for k in range(folds):
            test = set(order[k::folds])
            tr = [r for r in rows if r["prompt_id"] not in test]
            te = [r for r in rows if r["prompt_id"] in test]
            x, mu, sd = matrix(tr, names)
            w = fit_logistic(x, np.array([SCORE[r["grade"]] for r in tr]), l2)
            for r, s in zip(te, predict(w, matrix(te, names, mu, sd)[0])):
                out[r["candidate_id"]] += s / repeats
    return out


def fit(args):
    rows = j.read_jsonl(OUT / "features.jsonl")
    names = sorted(rows[0]["f"])
    unlocked = [r for r in rows if not r["locked"]]
    locked = [r for r in rows if r["locked"]]
    report = {"features": names, "rows": len(rows), "unlocked_prompts": len({r["prompt_id"] for r in unlocked}),
              "locked_prompts": len({r["prompt_id"] for r in locked}), "cv": {}, "baselines_cv": {}}

    def baselines(subset):
        f = lambda key: (lambda r: r["f"][key])
        out = {"random": summarise(random_pick(subset))}
        for name, fn in (("self_rerank", lambda r: r["rerank"] if r["rerank"] is not None else -9),
                         ("pmi", f("pmi")), ("mean_logp", f("mean_logp")), ("longest", f("log_words")),
                         ("shortest", lambda r: -r["f"]["log_words"]),
                         *[(k, f(k)) for k in OLD_JUDGES if k in names]):
            picks, auc = pick_stats(subset, fn)
            out[name] = {**summarise(picks), "auc": round(auc, 3)}
        return out

    report["baselines_cv"] = baselines(unlocked)
    best = None
    for l2 in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        oof = cv_scores(unlocked, names, l2)
        picks, auc = pick_stats(unlocked, lambda r: oof[r["candidate_id"]])
        res = {**summarise(picks), "auc": round(auc, 3)}
        report["cv"][str(l2)] = res
        print(f"l2 {l2}: CV top pick Good {res['good_rate']:.1%} {res['good_ci']}, AUC {res['auc']}", flush=True)
        if best is None or (res["auc"], res["good_rate"]) > (report["cv"][str(best)]["auc"],
                                                              report["cv"][str(best)]["good_rate"]):
            best = l2
    report["chosen_l2"] = best
    x, mu, sd = matrix(unlocked, names)
    w = fit_logistic(x, np.array([SCORE[r["grade"]] for r in unlocked]), best)
    judge = {"features": names, "mean": mu.tolist(), "std": sd.tolist(), "weights": w[:-1].tolist(),
             "bias": float(w[-1]), "l2": best, "trained_on": "unlocked gold prompts",
             "model_for_features": "experiments/preference_followup_candidate/model.pt"}
    (OUT / "judge.json").write_text(json.dumps(judge, indent=1), encoding="utf-8")
    report["weights"] = dict(sorted(zip(names, (w[:-1]).round(3).tolist()), key=lambda kv: -abs(kv[1])))
    # The one look at the locked prompts.
    s = dict(zip((r["candidate_id"] for r in locked), predict(w, matrix(locked, names, mu, sd)[0])))
    jp, auc = pick_stats(locked, lambda r: s[r["candidate_id"]])
    report["locked"] = {"judge": {**summarise(jp), "auc": round(auc, 3)}, "baselines": baselines(locked)}
    rp = random_pick(locked)
    sp, _ = pick_stats(locked, lambda r: r["rerank"] if r["rerank"] is not None else -9)
    report["locked"]["judge_minus_random"] = paired(jp, rp)
    report["locked"]["judge_minus_self_rerank"] = paired(jp, sp)
    # Pick quality by the picked reply's length, CV, all unlocked prompts.
    oof = cv_scores(unlocked, names, best)
    by = {}
    for r in unlocked:
        if is_model(r):
            by.setdefault(r["prompt_id"], []).append(r)
    report["cv_top_picks"] = [{"prompt": pid, "grade": max(cs, key=lambda r: oof[r["candidate_id"]])["grade"],
                               "text": max(cs, key=lambda r: oof[r["candidate_id"]])["text"][:120]}
                              for pid, cs in sorted(by.items())]
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("chosen_l2", "locked", "weights")}, indent=1))
    print("CV baselines:", json.dumps(report["baselines_cv"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--model", default=str(j.PRIVATE / "experiments/preference_followup_candidate/model.pt"))
    f.add_argument("--threads", type=int, default=6)
    sub.add_parser("fit")
    args = ap.parse_args()
    {"features": features, "fit": fit}[args.cmd](args)


if __name__ == "__main__":
    main()
