"""Live metrics for a running LM training run, without touching the trainer.

Watches <run-dir>/checkpoint.pt. When it changes, a copy is loaded (the trainer
may be mid-write, so load errors are retried), scored by the existing evaluators,
and one JSON line is appended to <run-dir>/metrics.jsonl. A few reply samples per
step go to <run-dir>/samples.jsonl. Those samples are model text learned from
private member chat: the file stays private and nothing here prints text.

A failing or missing evaluator never stops the watcher; its failure is noted on
the line. Steps already in metrics.jsonl are skipped.

  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_watch_metrics.py \
      cache/tomcat_lm/sweeps/stage_c/RUN --tokenizer cache/tomcat_lm/corpus_v2/tokenizer_6000.json
  ... --once     score the current checkpoint once and exit

Default device is cpu. With --device cuda, a failing evaluator is retried on cpu.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

import lm_eval_quiz as evalq
import lm_rerank
import lm_sample
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SEED = 1771
RERANK_PROMPTS = ROOT / "cache" / "tomcat_lm" / "trials" / "rerank_prompts.json"
DEFAULT_CORPUS = ROOT / "cache" / "tomcat_lm" / "corpus_v2"
SAMPLE_TOKENS, SAMPLE_TEMPERATURE, SAMPLE_TOP_P = 48, 0.8, 0.95


def quiz_accuracy(ctx) -> dict:
    """Share of cat_quiz_large items where the true line scores best (ties split)."""
    items = evalq.read_items(Path(ctx["corpus_dir"]) / "cat_quiz_large.jsonl")
    if ctx["limit_quiz"]:
        items = items[:ctx["limit_quiz"]]
    length, credit = ctx["model"].cfg.max_length, []
    for item in items:
        scores = evalq.item_scores(ctx["model"], ctx["tokenizer"], item, ctx["device"], length)
        best = max(scores)
        winners = [i for i, v in enumerate(scores) if abs(v - best) < 1e-8]
        credit.append(1 / len(winners) if 0 in winners else 0.0)
    return {"quiz_accuracy": sum(credit) / len(credit)}  # item count is not a metric; not charted


def cat_rank_metrics(res: dict) -> dict:
    """Corrected and raw cat-ranking MRR and top-5, from lm_eval_cat_rank.evaluate."""
    return {f"cat_rank_{mode}_{name}": res[f"{mode}_{key}"]["value"]
            for mode in ("corrected", "raw") for name, key in (("mrr", "mrr"), ("top5", "top5"))}


def swap_metrics(res: dict) -> dict:
    """Share of swapped contexts the true context beats, and nats/token lift from own context."""
    return {"swap_prefers_own": res["pairwise_win_rate"]["point"],
            "swap_lift": res["lift"]["swap"]["nats_per_token"]}


def memorisation_metrics(res: dict) -> dict:
    """Shares among generations of at least 6 words: contains a train 8-gram / 6-gram, exact copy."""
    gen = res["generation"]
    return {"mem_ge6_8gram": gen["ge6_contains_train_8gram_share"],
            "mem_ge6_6gram": gen["ge6_contains_train_6gram_share"],
            "mem_ge6_exact": gen["ge6_exact_train_message_share"]}


def part_quiz(ctx) -> dict:
    return quiz_accuracy(ctx)


def part_cat_rank(ctx) -> dict:
    import lm_eval_cat_rank as mod
    res = mod.evaluate(ctx["model"], ctx["tokenizer"], ctx["corpus_dir"], ctx["device"], ctx["limit_rank"], SEED)
    return cat_rank_metrics(res)


def part_swap(ctx) -> dict:
    import lm_eval_swap_plain as mod
    res = mod.evaluate(ctx["model"], ctx["tokenizer"], ctx["corpus_dir"], ctx["device"], ctx["limit_swap"], SEED)
    return swap_metrics(res)


def part_memorisation(ctx) -> dict:
    import lm_eval_memorisation as mod
    if ctx["cache"].get("mem_limit") != ctx["limit_mem"]:  # the train index depends only on limit and tokenizer
        ctx["cache"]["mem_reference"] = mod.load_reference(Path(ctx["corpus_dir"]), ctx["tokenizer"],
                                                           ctx["limit_mem"], SEED)
        ctx["cache"]["mem_limit"] = ctx["limit_mem"]
    res = mod.evaluate(ctx["model"], ctx["tokenizer"], ctx["corpus_dir"], ctx["device"], ctx["limit_mem"], SEED,
                       reference=ctx["cache"]["mem_reference"])
    return memorisation_metrics(res)


PARTS = [("quiz", part_quiz), ("cat_rank", part_cat_rank), ("swap", part_swap), ("memorisation", part_memorisation)]


def read_jsonl_dicts(path: Path) -> list[dict]:
    """Dict rows of a JSON-lines file; bad or truncated lines are skipped, a missing file gives []."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def done_steps(run_dir: Path) -> set:
    return {row.get("step") for row in read_jsonl_dicts(run_dir / "metrics.jsonl")}


def append_line(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()


def note_text(exc: BaseException) -> str:
    return f"failed: {type(exc).__name__}: {str(exc)[:120]}"


def evaluate_checkpoint(model, tokenizer, device, args, parts=PARTS) -> dict:
    """Run every part; a failure becomes a note. Returns the metrics line (without step/time)."""
    ctx = {"model": model, "tokenizer": tokenizer, "device": device, "corpus_dir": args.corpus_dir,
           "limit_quiz": args.limit_quiz, "limit_swap": args.limit_swap, "limit_rank": args.limit_rank,
           "limit_mem": args.limit_mem, "cache": {}}
    metrics, notes, timings = {}, {}, {}
    for name, fn in parts:
        started = time.monotonic()
        try:
            metrics.update(fn(ctx))
        except Exception as exc:  # noqa: BLE001 - one evaluator must never stop the watcher
            if ctx["device"].type != "cuda":
                notes[name] = note_text(exc)
            else:
                ctx["model"] = ctx["model"].to("cpu")
                ctx["device"] = torch.device("cpu")
                try:
                    metrics.update(fn(ctx))
                    notes[name] = f"cuda {note_text(exc)}; reran on cpu, ok"
                except Exception as exc2:  # noqa: BLE001
                    notes[name] = f"cuda {note_text(exc)}; cpu {note_text(exc2)}"
        timings[name] = round(time.monotonic() - started, 1)
    return {"metrics": metrics, "notes": notes, "timings": timings, "device": ctx["device"].type}


def write_samples(model, tokenizer, device, step: int, path: Path, prompts_path: Path = RERANK_PROMPTS) -> int:
    """One generated reply per prompt. Text goes to the private file only."""
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    banned = lm_sample.banned_ids(tokenizer)
    generator = torch.Generator().manual_seed(SEED)
    for index, prompt in enumerate(prompts):
        session = {"year": 2026, "channel": prompt.get("channel", "general"), "msgs": prompt["msgs"]}
        prefix = lm_rerank.chat_prefix(model, tokenizer, session)
        reply = lm_sample.generate(model, tokenizer, prefix, device, 1, SAMPLE_TOKENS, SAMPLE_TEMPERATURE,
                                   SAMPLE_TOP_P, banned, generator)
        text = " / ".join(lm_sample.render(tokenizer, [lm_rerank.bot_speaker(prefix)] + reply))
        append_line(path, {"step": step, "index": index, "channel": session["channel"],
                           "reply": text, "tokens": len(reply),
                           "unfinished": bool(reply) and reply[-1] != "<eom>",
                           "unsendable": lm_sample.is_unsendable(text)})
    return len(prompts)


def load_snapshot(checkpoint: Path, scratch: Path, tokenizer, device, tries: int = 5, pause: float = 3.0):
    """Copy the live checkpoint and load the copy; retry while the trainer is mid-write."""
    last = None
    for _ in range(tries):
        try:
            shutil.copyfile(checkpoint, scratch)
            return lm_sample.load_model(scratch, tokenizer, device)
        except Exception as exc:  # noqa: BLE001 - a half-written file is expected; retry
            last = exc
            time.sleep(pause)
    raise RuntimeError(f"could not load a snapshot of checkpoint.pt: {type(last).__name__}")


def process_once(run_dir: Path, tokenizer, device, args, state: dict) -> bool:
    """Score the live checkpoint if it changed and its step is new. Returns True if a line was written."""
    checkpoint = run_dir / "checkpoint.pt"
    if not checkpoint.exists():
        return False
    stat = checkpoint.stat()
    key = (stat.st_mtime_ns, stat.st_size)
    if key == state.get("seen"):
        return False
    scratch = run_dir / ".watch_snapshot.pt"
    try:
        model, step = load_snapshot(checkpoint, scratch, tokenizer, device)
        state["seen"] = key
        if step is None or step in state["done"]:
            return False
        started = time.monotonic()
        result = evaluate_checkpoint(model, tokenizer, device, args)
        device = torch.device(result["device"])  # cpu if a cuda evaluator fell back
        try:
            n_prompts = write_samples(model, tokenizer, device, step, run_dir / "samples.jsonl")
        except Exception as exc:  # noqa: BLE001 - samples are optional; the metrics line still counts
            n_prompts = 0
            result["notes"]["samples"] = note_text(exc)
        row = {"step": step, "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "wall_seconds": round(time.monotonic() - started, 1), "sample_prompts": n_prompts,
               "metrics": result["metrics"], "notes": result["notes"], "timings": result["timings"]}
        append_line(run_dir / "metrics.jsonl", row)
        state["done"].add(step)
        print(json.dumps({"step": step, "metrics": row["metrics"], "timings": row["timings"],
                          "notes": row["notes"], "wall_seconds": row["wall_seconds"]}), flush=True)
        return True
    finally:
        scratch.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path, help="training run directory holding checkpoint.pt")
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--interval", type=float, default=60.0, help="seconds between checkpoint checks")
    ap.add_argument("--once", action="store_true", help="score the current checkpoint once and exit")
    ap.add_argument("--limit-quiz", type=int, default=0, help="quiz items (0 = all)")
    ap.add_argument("--limit-swap", type=int, default=300)
    ap.add_argument("--limit-rank", type=int, default=150)
    ap.add_argument("--limit-mem", type=int, default=60)
    args = ap.parse_args()
    if not args.run_dir.is_dir():
        ap.error(f"not a directory: {args.run_dir}")
    if args.interval <= 0:
        ap.error("--interval must be positive")
    device = torch.device(args.device)
    tokenizer = Tokenizer.load(args.tokenizer)
    state = {"seen": None, "done": done_steps(args.run_dir)}
    try:
        while True:
            try:
                wrote = process_once(args.run_dir, tokenizer, device, args, state)
            except RuntimeError as exc:  # snapshot kept failing to load; try again at the next check
                if args.once:
                    print(f"error: {exc}", flush=True)
                    return 1
                print(f"skipped this check: {exc}", flush=True)
                wrote = False
            if args.once:
                if not wrote:
                    print("no new checkpoint step to score", flush=True)
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
