"""Score TomCat LM checkpoints on the WHOLE validation split, with honest intervals.

The trainer's end-of-run byte score uses 64 validation sessions and its in-training
val_loss uses a fixed 400-session subset, which is too small to rank models reliably.
This scorer runs the trainer's own functions (lm_train.evaluate_text_bytes,
session_stream, make_batch, non_chat_positions, validation_index; lm_sample.load_model)
over every validation session of a corpus build, so the numbers are defined exactly as
the trainer defines them. Only the session selection changes: all of them.

Per checkpoint it reports bits per UTF-8 byte (over messages that pass the trainer's
exact-round-trip filter) and nats per scored token (over validation windows with the
trainer's --mask-non-chat / --mask-placeholders masking), each with a 95% interval from
resampling whole calendar days. Every pair of checkpoints gets a paired day-bootstrap
interval on the difference and a verdict.

    .venv/Scripts/python.exe scripts/lm_eval_full_val.py --reproduce
    .venv/Scripts/python.exe scripts/lm_eval_full_val.py --checkpoint NAME=PATH ... \\
        --output cache/tomcat_lm/analysis/full_val_scorecard.json

Local research only: writes numbers and session dates under cache/tomcat_lm.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
CORPUS = PRIVATE / "corpus_v2"
TOKENIZER = CORPUS / "tokenizer_6000.json"
REPRODUCE_CHECKPOINT = PRIVATE / "sweeps" / "stage_c" / "c05_w320_l6" / "model.pt"
BOOTSTRAP_SEED = 1771
BOOTSTRAP_RESAMPLES = 2000
REPRODUCE_TOLERANCE = 1e-3
LN2 = math.log(2)
METRICS = ("bits_per_byte", "nats_per_token")

_DEPS = None


def _deps():
    """torch and the trainer modules, imported on first use.

    Keeps the statistics importable (and testable) in an environment without torch.
    """
    global _DEPS
    if _DEPS is None:
        here = str(Path(__file__).resolve().parent)
        if here not in sys.path:
            sys.path.insert(0, here)
        import torch
        from torch.nn import functional as F

        import lm_sample
        import lm_train
        from lm_tokenizer import Tokenizer
        _DEPS = types.SimpleNamespace(torch=torch, F=F, lm=lm_train, sample=lm_sample, Tokenizer=Tokenizer)
    return _DEPS


# ---------------------------------------------------------------- inputs

def parse_checkpoint_args(items):
    """`NAME=PATH` strings to an ordered {name: Path}; names must be unique."""
    out = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name.strip() or not path.strip():
            raise ValueError(f"--checkpoint needs NAME=PATH, got {item!r}")
        if name in out:
            raise ValueError(f"duplicate checkpoint name {name!r}")
        out[name] = Path(path)
    return out


def comparison_tokenizer_paths(tokenizer_path: Path) -> list[Path]:
    """The other tokenizer_*.json files of the same corpus build, sorted by name."""
    primary = tokenizer_path.resolve()
    return sorted(p for p in tokenizer_path.parent.glob("tokenizer_*.json") if p.resolve() != primary)


def mask_settings(checkpoint: Path) -> dict:
    """The masking the trainer used for this checkpoint, from report.json beside it.

    The checkpoint payload does not store these flags; the run's report.json does.
    A report without the key (written before the option existed) counts as on.
    """
    report = checkpoint.parent / "report.json"
    data = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
    values, missing = {}, []
    for key in ("mask_non_chat", "mask_placeholders"):
        if key in data:
            values[key] = bool(data[key])
        else:
            values[key] = True
            missing.append(key)
    if not report.exists():
        source = "default on (no report.json beside checkpoint)"
    elif missing:
        source = f"report.json; default on for absent {', '.join(missing)}"
    else:
        source = "report.json"
    return {**values, "source": source}


def checkpoint_meta(path: Path) -> dict:
    saved = _deps().torch.load(path, map_location="cpu", weights_only=False)
    meta = {"step": saved.get("step"), "max_length": int(saved["config"]["max_length"])}
    del saved
    return meta


# ---------------------------------------------------------------- validation days

def split_days(sessions_path: Path, index: dict, split: str = "val") -> list[tuple[str, dict]]:
    """Index entries of one corpus split grouped by session date, in date order.

    Each per-day entry is a trainer index holding only that day's sessions under
    "val" (whatever split they came from), because the trainer's own functions
    (evaluate_text_bytes, session_stream(..., "val", ...)) read that key. A day is
    then scored exactly as the trainer scores its validation split.
    """
    by_day: dict[str, list] = {}
    with sessions_path.open("rb") as fh:
        for first, offset in index.get(split, []):
            fh.seek(offset)
            day = json.loads(fh.readline())["day"]
            by_day.setdefault(day, []).append((first, offset))
    return [(day, {**index, "val": entries}) for day, entries in sorted(by_day.items())]


def validation_days(sessions_path: Path, index: dict) -> list[tuple[str, dict]]:
    """Validation index entries grouped by session date, in date order (split_days on "val")."""
    return split_days(sessions_path, index, "val")


# ---------------------------------------------------------------- per-message byte scores

FORBIDDEN_TOKENS = frozenset({"<unk>", "<emoji_rare>", "<xemoji>"})


def exact_round_trip(text: str, tokenizer, comparisons) -> bool:
    """lm_train.evaluate_text_bytes's filter: text decodes back exactly under every tokenizer."""
    if not text:
        return False
    tokens = tokenizer.tokens(text)
    if tokenizer.decode(tokens) != text or FORBIDDEN_TOKENS.intersection(tokens):
        return False
    for other in comparisons:
        other_tokens = other.tokens(text)
        if other.decode(other_tokens) != text or FORBIDDEN_TOKENS.intersection(other_tokens):
            return False
    return True


def message_requests(row: dict, tokenizer, length: int, exact):
    """The trainer's per-message scoring requests for one session.

    Mirrors lm_train.evaluate_text_bytes step for step (history, prefix/suffix split,
    quote handling, pieces of length // 2), minus the context-ablation pass. `exact(i,
    text)` says whether message i passes the round-trip filter (precomputed by the
    caller, so the comparison tokenizers need not run per checkpoint). Yields
    (message index, utf-8 bytes, text tokens, [(context ids, piece ids), ...]).
    """
    lm = _deps().lm
    ids_for_session = lm.ids_for_session
    empty = {**row, "msgs": []}
    header = ids_for_session(tokenizer, empty, True)[:-1]
    earlier, earlier_tokens = [], 0
    for number, message in enumerate(row["msgs"]):
        text = message["text"]
        stub = {**row, "msgs": [{**message, "text": ""}]}
        body = ids_for_session(tokenizer, stub, False)[2:-2]
        prefix_length = 3 if message.get("re") else 1
        if tokenizer.id.get("<quote_end>") in body:
            prefix_length = body.index(tokenizer.id["<quote_end>"]) + 1
        prefix, suffix = body[:prefix_length], body[prefix_length:]
        target = [tokenizer.id[t] for t in tokenizer.tokens(text)]
        if target and exact(number, text):
            pieces, pos = [], 0
            while pos < len(target):
                piece = target[pos:pos + max(1, length // 2)]
                context = lm.text_context(header, earlier, prefix + target[:pos], len(piece), length)
                pieces.append((context, piece))
                pos += len(piece)
            yield number, len(text.encode("utf-8")), len(target), pieces
        earlier.append(prefix + target + suffix + [tokenizer.id["<eom>"]])
        earlier_tokens += len(earlier[-1])
        while earlier_tokens > length:
            earlier_tokens -= len(earlier.pop(0))


def score_pieces(model, requests, device, pad: int, batch_size: int = 32) -> list[float]:
    """Summed negative log likelihood (nats) of each (context, piece) request, batched.

    Right padding cannot change a causal model's earlier positions, so each sum
    equals the trainer's one-request-at-a-time score up to float rounding.
    """
    d = _deps()
    torch, F = d.torch, d.F
    out = [0.0] * len(requests)
    order = sorted(range(len(requests)), key=lambda k: len(requests[k][0]) + len(requests[k][1]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            group = order[start:start + batch_size]
            seqs = [requests[k][0] + requests[k][1][:-1] for k in group]
            width = max(map(len, seqs))
            x = torch.full((len(seqs), width), pad, dtype=torch.long)
            for i, s in enumerate(seqs):
                x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            logp = F.log_softmax(model(x.to(device)).float(), dim=-1)
            for i, k in enumerate(group):
                context, piece = requests[k]
                rows = logp[i, len(context) - 1:len(context) - 1 + len(piece)]
                target = torch.tensor(piece, dtype=torch.long, device=rows.device)
                out[k] = -rows.gather(1, target[:, None]).sum().item()
    return out


def text_bytes_per_message(model, sessions, tokenizer, device, length: int, exact_flags: dict,
                           batch_size: int = 32) -> list[dict]:
    """Per-message text log loss on whole sessions, defined as lm_train.evaluate_text_bytes.

    `sessions` are corpus rows; `exact_flags[session id]` lists, per message, whether it
    passes the round-trip filter. Returns one record per scored message:
    {session_id, day, message, utf8_bytes, tokens, nll_nats}. The sums over a split
    equal evaluate_text_bytes's totals (checked in test_lm_scorecard.py).
    """
    pad = tokenizer.id["<pad>"]
    meta, requests, owners = [], [], []
    for row in sessions:
        flags = exact_flags[row["id"]]
        for number, nbytes, ntokens, pieces in message_requests(row, tokenizer, length,
                                                                lambda i, _t, f=flags: bool(f[i])):
            meta.append({"session_id": row["id"], "day": row["day"], "message": number,
                         "utf8_bytes": nbytes, "tokens": ntokens, "nll_nats": 0.0})
            for piece in pieces:
                requests.append(piece)
                owners.append(len(meta) - 1)
    model.eval()
    for owner, value in zip(owners, score_pieces(model, requests, device, pad, batch_size)):
        meta[owner]["nll_nats"] += value
    return meta


# ---------------------------------------------------------------- scoring

def nll_over_windows(model, rows, tokenizer, device, batch_size, masks):
    """Summed negative log likelihood (nats) and scored-token count, as lm_train.evaluate
    computes them, with the trainer's non-chat masking applied when it was used."""
    d = _deps()
    lm, torch = d.lm, d.torch
    pad = tokenizer.id["<pad>"]
    slot_ids = [tokenizer.id[s] for s in lm.SPEAKERS if s in tokenizer.id]
    model.eval()
    loss, count = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            ignore = None
            if masks["mask_non_chat"]:
                ignore = [lm.non_chat_positions(row, tokenizer, slot_ids, masks["mask_placeholders"])
                          for row in chunk]
            x, y = lm.make_batch(chunk, pad, device, ignore)
            logits = model(x)
            loss += d.F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100,
                                      reduction="sum").item()
            count += y.ne(-100).sum().item()
    return loss, count


def score_day(model, sessions_path, day_index, tokenizer, comparisons, device, length, masks, batch_size):
    lm = _deps().lm
    entries = day_index["val"]
    text = lm.evaluate_text_bytes(model, sessions_path, day_index, tokenizer, comparisons, device,
                                  length, len(entries))
    byte_count = text["utf8_bytes"]
    byte_nll = text["bits_per_utf8_byte"] * LN2 * byte_count if byte_count else 0.0
    rows = list(lm.session_stream(sessions_path, day_index, tokenizer, "val", length, random.Random(0)))
    token_nll, tokens = nll_over_windows(model, rows, tokenizer, device, batch_size, masks)
    return {"sessions": len(entries), "messages": text["messages"],
            "excluded_messages": text["excluded_messages"], "utf8_bytes": byte_count,
            "byte_nll_nats": byte_nll, "windows": len(rows), "tokens": tokens,
            "token_nll_nats": token_nll}


def load_model(path: Path, tokenizer, device_name: str):
    d = _deps()
    device = d.torch.device(device_name)
    model, step = d.sample.load_model(path, tokenizer, device)
    return model, device, step


def score_checkpoint(path: Path, device_name: str, tokenizer, comparisons, sessions_path: Path,
                     days, batch_size: int, log=print) -> dict:
    meta = checkpoint_meta(path)
    model, device, _ = load_model(path, tokenizer, device_name)
    parameters = sum(p.numel() for p in model.parameters())
    masks = mask_settings(path)
    per_day = []
    for day, day_index in days:
        row = score_day(model, sessions_path, day_index, tokenizer, comparisons, device,
                        meta["max_length"], masks, batch_size)
        per_day.append({"day": day, **row})
    log(json.dumps({"stage": "scored", "checkpoint": path.as_posix(), "device": device_name,
                    "days": len(per_day)}))
    return {"parameters": parameters, "step": meta["step"], "max_length": meta["max_length"],
            "device": device_name, "mask_non_chat": masks["mask_non_chat"],
            "mask_placeholders": masks["mask_placeholders"], "mask_source": masks["source"],
            "per_day": per_day}


def score_with_fallback(fn, device_name: str, log=print):
    """Run fn(device); on a CUDA failure (for example, memory held by a training run), rerun on CPU."""
    try:
        return fn(device_name), device_name
    except Exception as exc:  # noqa: BLE001 - any CUDA failure falls back to CPU
        if device_name != "cuda":
            raise
        log(json.dumps({"stage": "fallback", "from": "cuda", "to": "cpu", "error": type(exc).__name__}))
        return fn("cpu"), "cpu"


# ---------------------------------------------------------------- statistics

def day_bootstrap_draws(n_days: int, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED):
    """Indices of resampled days, shape (resamples, n_days). Shared by every checkpoint so pairs are paired."""
    return np.random.default_rng(seed).integers(0, n_days, size=(resamples, n_days))


def bootstrap_ratio(num, den, draws, scale):
    """Resampled sum(num)/(scale*sum(den)), one value per resample."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return num[draws].sum(axis=1) / (scale * den[draws].sum(axis=1))


def percentile_interval(samples):
    ok = samples[np.isfinite(samples)]
    if ok.size == 0:
        raise ValueError("no finite bootstrap samples")
    low, high = np.percentile(ok, [2.5, 97.5])
    return float(low), float(high)


def metrics_for(per_day, draws) -> dict:
    """Point estimate and bootstrap samples for both metrics of one checkpoint.

    The point estimate pools every validation day; the samples resample whole days.
    """
    arr = {key: np.array([row[key] for row in per_day], dtype=float)
           for key in ("byte_nll_nats", "utf8_bytes", "token_nll_nats", "tokens")}
    out = {}
    specs = (("bits_per_byte", "byte_nll_nats", "utf8_bytes", LN2),
             ("nats_per_token", "token_nll_nats", "tokens", 1.0))
    for key, num_key, den_key, scale in specs:
        num, den = arr[num_key], arr[den_key]
        out[key] = {"point": float(num.sum() / (scale * den.sum())),
                    "samples": bootstrap_ratio(num, den, draws, scale)}
    return out


def verdict(low: float, high: float) -> str:
    """Both metrics are losses (lower is better). Cannot tell unless the interval excludes zero."""
    if high < 0:
        return "A better"
    if low > 0:
        return "B better"
    return "cannot tell"


def compare_pair(name_a: str, name_b: str, metrics_a: dict, metrics_b: dict) -> dict:
    pair = {"a": name_a, "b": name_b}
    for key in METRICS:
        diff = metrics_a[key]["point"] - metrics_b[key]["point"]
        low, high = percentile_interval(metrics_a[key]["samples"] - metrics_b[key]["samples"])
        pair[key] = {"a_minus_b": diff, "ci95": [low, high], "verdict": verdict(low, high)}
    return pair


# ---------------------------------------------------------------- reproduce check

def reproduce(checkpoint: Path, tokenizer, comparisons, sessions_path: Path, device_name: str, log=print) -> dict:
    """Re-run the trainer's own 64-session end-of-run scores on the final model and compare."""
    d = _deps()
    lm = d.lm
    report = json.loads((checkpoint.parent / "report.json").read_text(encoding="utf-8"))
    count = int(report["validation_sessions"])
    index, _ = lm.index_sessions(sessions_path)
    selected = lm.validation_index(index, count, report["validation_sampling"])
    meta = checkpoint_meta(checkpoint)
    model, device, _ = load_model(checkpoint, tokenizer, device_name)
    text = lm.evaluate_text_bytes(model, sessions_path, selected, tokenizer, comparisons, device,
                                  meta["max_length"], count)
    rows = list(lm.session_stream(sessions_path, selected, tokenizer, "val", meta["max_length"], random.Random(0)))
    val = lm.evaluate(model, rows, tokenizer.id["<pad>"], device, int(report["batch_size"]))

    def check(recomputed, expected):
        return {"recomputed": recomputed, "report": expected, "abs_diff": abs(recomputed - expected),
                "ok": abs(recomputed - expected) < REPRODUCE_TOLERANCE}

    result = {
        "checkpoint": checkpoint.as_posix(), "device": device_name, "sessions": len(selected["val"]),
        "messages": {"recomputed": text["messages"], "report": report["byte_validation"]["messages"]},
        "utf8_bytes": {"recomputed": text["utf8_bytes"], "report": report["byte_validation"]["utf8_bytes"]},
        "bits_per_utf8_byte": check(text["bits_per_utf8_byte"],
                                    report["byte_validation"]["bits_per_utf8_byte"]),
        "nats_per_token_unmasked": check(val["nats_per_token"], report["validation"]["nats_per_token"]),
    }
    result["ok"] = (result["bits_per_utf8_byte"]["ok"] and result["nats_per_token_unmasked"]["ok"]
                    and result["messages"]["recomputed"] == result["messages"]["report"]
                    and result["utf8_bytes"]["recomputed"] == result["utf8_bytes"]["report"])
    log(json.dumps({"stage": "reproduce", **{k: v for k, v in result.items() if k != "checkpoint"}}))
    return result


# ---------------------------------------------------------------- main

def build_scorecard(checkpoints: dict, tokenizer, comparisons, sessions_path: Path, days,
                    device_name: str, batch_size: int, tokenizer_path: Path, log=print,
                    split: str = "val") -> dict:
    scored, used = {}, {}
    for name, path in checkpoints.items():
        result, used_device = score_with_fallback(
            lambda dev, p=path: score_checkpoint(p, dev, tokenizer, comparisons, sessions_path, days,
                                                 batch_size, log=log),
            device_name, log=log)
        scored[name] = {"path": path.as_posix(), **result}
        used[name] = used_device
    draws = day_bootstrap_draws(len(days))
    metrics = {}
    for name, info in scored.items():
        metrics[name] = metrics_for(info["per_day"], draws)
        totals = {k: sum(row[k] for row in info["per_day"]) for k in
                  ("sessions", "messages", "excluded_messages", "utf8_bytes", "windows", "tokens")}
        info["totals"] = totals
        info["bits_per_utf8_byte"] = metrics[name]["bits_per_byte"]["point"]
        info["bits_per_utf8_byte_ci95"] = list(percentile_interval(metrics[name]["bits_per_byte"]["samples"]))
        info["nats_per_token"] = metrics[name]["nats_per_token"]["point"]
        info["nats_per_token_ci95"] = list(percentile_interval(metrics[name]["nats_per_token"]["samples"]))
    names = list(scored)
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs.append(compare_pair(a, b, metrics[a], metrics[b]))
    first = next(iter(scored.values()))["per_day"]
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sessions_file": sessions_path.as_posix(), "tokenizer": tokenizer_path.as_posix(),
        "comparison_tokenizers": [p.name for p in comparison_tokenizer_paths(tokenizer_path)],
        "split": split,
        "validation": {"days": len(days), "sessions": sum(r["sessions"] for r in first)},
        "bootstrap": {"unit": "calendar day", "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED,
                      "interval": "2.5th-97.5th percentile", "pairing": "same resampled days for every checkpoint"},
        "device_requested": device_name, "device_used": used,
        "checkpoints": scored, "pairs": pairs,
    }


def print_table(card: dict, out=print):
    out(f"{'name':<22}{'params':>12}  {'bits/byte':>9}  {'95% interval':<19}  {'nats/tok':>8}  {'95% interval':<19}")
    for name, info in card["checkpoints"].items():
        b, n = info["bits_per_utf8_byte_ci95"], info["nats_per_token_ci95"]
        out(f"{name:<22}{info['parameters']:>12,}  {info['bits_per_utf8_byte']:>9.4f}  "
            f"{'[%.4f, %.4f]' % (b[0], b[1]):<19}  {info['nats_per_token']:>8.4f}  "
            f"{'[%.4f, %.4f]' % (n[0], n[1]):<19}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=CORPUS,
                    help="corpus build holding sessions.jsonl and the tokenizers (default corpus_v2)")
    ap.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    ap.add_argument("--split", default="val",
                    help="corpus split to score (default val; e.g. quiz, held out by every corpus build)")
    ap.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH",
                    help="checkpoint to score; repeat for several")
    ap.add_argument("--output", type=Path, default=None, help="JSON output inside cache/tomcat_lm")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--batch-size", type=int, default=8, help="windows per forward pass (kept small: GPU is shared)")
    ap.add_argument("--reproduce", action="store_true",
                    help="check that the trainer's 64-session scores reproduce report.json for the "
                         "--reproduce-checkpoint (default c05 model.pt), then exit")
    ap.add_argument("--reproduce-checkpoint", type=Path, default=REPRODUCE_CHECKPOINT)
    args = ap.parse_args(argv)
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    if args.output is not None and not args.output.resolve().is_relative_to(PRIVATE.resolve()):
        ap.error("output must be inside cache/tomcat_lm")
    sessions_path = args.corpus / "sessions.jsonl"
    d = _deps()
    tokenizer = d.Tokenizer.load(args.tokenizer)
    comparisons = [d.Tokenizer.load(p) for p in comparison_tokenizer_paths(args.tokenizer)]

    if args.reproduce:
        result, used = score_with_fallback(
            lambda dev: reproduce(args.reproduce_checkpoint, tokenizer, comparisons, sessions_path, dev),
            args.device)
        print(json.dumps(result, indent=2))
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"reproduce": result}, indent=2) + "\n", encoding="utf-8")
        return 0 if result["ok"] else 1

    if not args.checkpoint or args.output is None:
        ap.error("scoring needs --checkpoint NAME=PATH (one or more) and --output")
    checkpoints = parse_checkpoint_args(args.checkpoint)
    index, _ = d.lm.index_sessions(sessions_path)
    days = split_days(sessions_path, index, args.split)
    if not days:
        raise SystemExit(f"no {args.split} sessions")
    card = build_scorecard(checkpoints, tokenizer, comparisons, sessions_path, days, args.device,
                           args.batch_size, args.tokenizer, split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print_table(card, out=print)
    print(json.dumps({"stage": "wrote", "output": args.output.as_posix(), "pairs": len(card["pairs"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
