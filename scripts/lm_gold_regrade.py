"""Blind re-grade of replies AJ already graded, to measure how often AJ agrees with AJ.

That agreement is the ceiling for any judge: a judge can't be expected to match AJ's grades
more often than AJ's own second pass does.

prepare  Pick whole prompts from gold_review/labels.sqlite3 (read only) at random, with every
         reply AJ graded on them, and write a fresh database for the re-grade with the prompts
         and the replies in a new random order. Candidate ids are kept, so grades map back.
serve    The same grading page as the first pass (gold_server.py), on the re-grade database.
report   Compare the re-grade with the first pass: exact agreement, and the same pair-ordering
         score lm_panel_judge.py reports for judges ("gold pairs"), so the numbers line up.

    .venv/Scripts/python.exe scripts/lm_gold_regrade.py prepare --name regrade_20261120 --prompts 7
    .venv/Scripts/python.exe -u scripts/lm_gold_regrade.py serve --name regrade_20261120 192.168.50.52 8769 192.168.50.0/24
    .venv/Scripts/python.exe scripts/lm_gold_regrade.py report --name regrade_20261120
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD_DIR = ROOT / "cache" / "tomcat_lm" / "gold_review"
GOLD = GOLD_DIR / "labels.sqlite3"
RANK = {"good": 2, "meh": 1, "bad": 0}
CURRENT = """SELECT g.candidate_id, g.grade FROM grades g
             JOIN (SELECT candidate_id, MAX(grade_id) AS last FROM grades GROUP BY candidate_id) m
             ON g.grade_id = m.last"""


def ro(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def db_path(name: str) -> Path:
    return GOLD_DIR / name / "labels.sqlite3"


def prepare(args):
    out = db_path(args.name)
    if out.exists():
        raise SystemExit(f"{out} exists; pick another --name (re-grades are never overwritten)")
    src = ro(GOLD)
    graded = {r["candidate_id"] for r in src.execute(CURRENT)}
    prompts = [r["prompt_id"] for r in src.execute("SELECT prompt_id FROM prompts ORDER BY position")]
    full = [p for p in prompts if all(c["candidate_id"] in graded for c in src.execute(
        "SELECT candidate_id FROM candidates WHERE prompt_id = ?", (p,)))]
    rng = random.Random(args.seed)
    chosen = rng.sample(full, args.prompts)
    out.parent.mkdir(parents=True, exist_ok=True)
    dst = sqlite3.connect(out)
    for (sql,) in src.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND name != 'sqlite_sequence'"):
        dst.execute(sql)
    with dst:
        dst.execute("INSERT INTO meta (key, value) VALUES (?, ?)",
                    ("regrade_of", json.dumps({"source": str(GOLD.relative_to(ROOT)), "seed": args.seed})))
        cols = [r[1] for r in src.execute("PRAGMA table_info(prompts)")]
        for pos, pid in enumerate(chosen):
            row = dict(src.execute("SELECT * FROM prompts WHERE prompt_id = ?", (pid,)).fetchone())
            row["position"] = pos
            dst.execute(f"INSERT INTO prompts ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                        [row[c] for c in cols])
        ccols = [r[1] for r in src.execute("PRAGMA table_info(candidates)")]
        n = 0
        for pid in chosen:
            cands = [dict(r) for r in src.execute("SELECT * FROM candidates WHERE prompt_id = ?", (pid,))]
            old = [c["candidate_id"] for c in sorted(cands, key=lambda c: c["position"])]
            # A new order, never the order of the first pass when that can be avoided.
            for _ in range(20):
                rng.shuffle(cands)
                if [c["candidate_id"] for c in cands] != old or len(cands) < 2:
                    break
            for pos, c in enumerate(cands):
                c["position"] = pos
                dst.execute(f"INSERT INTO candidates ({','.join(ccols)}) VALUES ({','.join('?' * len(ccols))})",
                            [c[k] for k in ccols])
                n += 1
    first = collections.Counter(r["grade"] for r in src.execute(CURRENT)
                                if r["candidate_id"] in {c for (c,) in dst.execute("SELECT candidate_id FROM candidates")})
    print(json.dumps({"db": str(out.relative_to(ROOT)), "prompts": len(chosen), "replies": n,
                      "first_pass_grades": dict(first)}))


def serve(args):
    sys.path.insert(0, str(GOLD_DIR))
    import gold_server
    with gold_server.make_server(args.host, args.port, args.lan, db=db_path(args.name)) as server:
        print(f"{gold_server.now()} http://{args.host}:{args.port}/ ({args.name})", flush=True)
        server.serve_forever()


def kappa(pairs, weighted):
    """Cohen's kappa for two passes on good/meh/bad; weighted = linear weights (meh is between)."""
    k = 3
    n = len(pairs)
    obs = [[0] * k for _ in range(k)]
    for a, b in pairs:
        obs[a][b] += 1
    ra = [sum(obs[i]) / n for i in range(k)]
    rb = [sum(obs[i][j] for i in range(k)) / n for j in range(k)]
    w = [[1 - abs(i - j) / (k - 1) if weighted else float(i == j) for j in range(k)] for i in range(k)]
    po = sum(w[i][j] * obs[i][j] for i in range(k) for j in range(k)) / n
    pe = sum(w[i][j] * ra[i] * rb[j] for i in range(k) for j in range(k))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def report(args):
    re_db = ro(db_path(args.name))
    second = {r["candidate_id"]: RANK[r["grade"]] for r in re_db.execute(CURRENT)}
    total = re_db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
    src = ro(GOLD)
    first = {r["candidate_id"]: RANK[r["grade"]] for r in src.execute(CURRENT)}
    rows = [dict(r) for r in src.execute("SELECT candidate_id, prompt_id, source FROM candidates")]
    rows = [r for r in rows if r["candidate_id"] in second]
    if not rows:
        raise SystemExit("no re-grades yet")
    pairs = [(first[r["candidate_id"]], second[r["candidate_id"]]) for r in rows]
    exact = sum(a == b for a, b in pairs) / len(pairs)
    # Same score as the judges' "gold pairs": within a prompt, pairs the first pass graded differently,
    # share the second pass orders the same way (ties count half).
    by_prompt = collections.defaultdict(list)
    for r in rows:
        by_prompt[r["prompt_id"]].append(r)
    hits = n = 0.0
    hits_m = n_m = 0.0
    for group in by_prompt.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i]["candidate_id"], group[j]["candidate_id"]
                if first[a] == first[b]:
                    continue
                h = 0.5 if second[a] == second[b] else float((second[a] > second[b]) == (first[a] > first[b]))
                hits += h
                n += 1
                if not {group[i]["source"], group[j]["source"]} & {"real", "other_real"}:
                    hits_m += h
                    n_m += 1
    moves = collections.Counter(f"{'bmg'[a]}->{'bmg'[b]}" for a, b in pairs if a != b)
    result = {"regraded": len(pairs), "of": total, "exact_agreement": round(exact, 3),
              "kappa": round(kappa(pairs, False), 3), "weighted_kappa": round(kappa(pairs, True), 3),
              "gold_pairs": round(hits / n, 3) if n else None, "gold_pairs_n": int(n),
              "gold_pairs_model_only": round(hits_m / n_m, 3) if n_m else None, "model_only_n": int(n_m),
              "changes (b=bad m=meh g=good)": dict(moves.most_common())}
    print(json.dumps(result, indent=1))
    (db_path(args.name).parent / "report.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--name", required=True)
    p.add_argument("--prompts", type=int, default=7)
    p.add_argument("--seed", type=int, default=20261120)
    s = sub.add_parser("serve")
    s.add_argument("--name", required=True)
    s.add_argument("host")
    s.add_argument("port", type=int)
    s.add_argument("lan")
    r = sub.add_parser("report")
    r.add_argument("--name", required=True)
    args = ap.parse_args()
    {"prepare": prepare, "serve": serve, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
