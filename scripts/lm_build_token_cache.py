"""Build lm_train.py's token cache for a corpus with several processes, so a big corpus (MuonKahuna's stage 0,
~4.6B tokens: ~4.8 h in one process) isn't tokenized on Colab time. The output is the file lm_train.py would
write itself (`<corpus>/token_cache_<tokenizer stem>.npz`, same arrays, same key), so lm_train loads it instead
of rebuilding. Each worker runs lm_train.TokenCache.build on a slice of the train sessions and saves its arrays;
the slices are joined through a memory-mapped file, so the full token array is never in RAM twice.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_build_token_cache.py \
        --corpus cache/tomcat_lm/public/stage0/corpus_all --tokenizer cache/tomcat_lm/corpus/tokenizer_6000.json
"""
import argparse
import gc
import hashlib
import json
import multiprocessing
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_train  # noqa: E402
from lm_tokenizer import Tokenizer  # noqa: E402


def work(job):
    sessions, tokenizer_path, offsets, part = job
    cache = lm_train.TokenCache.build(Path(sessions), offsets, Tokenizer.load(Path(tokenizer_path)))
    np.save(part.with_suffix(".tokens.npy"), cache.tokens)
    np.save(part.with_suffix(".msg_end.npy"), cache.msg_end)
    np.save(part.with_suffix(".sess_msg.npy"), cache.sess_msg)
    meta = {"years": cache.years, "channels": cache.channels, "days": cache.days,
            "mentions": {str(k): v for k, v in cache.mentions.items()}}
    marker = part.with_suffix(".meta.json")
    pending = part.with_suffix(".pending")
    pending.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    pending.replace(marker)
    return len(offsets)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parts", type=int, default=64, help="slices (more = smaller per-worker memory)")
    ap.add_argument("--check", type=int, default=300, help="sessions to compare against a one-process build")
    args = ap.parse_args()
    sessions = args.corpus / "sessions.jsonl"
    out = args.corpus / f"token_cache_{args.tokenizer.stem}.npz"
    if min(args.parts, args.workers, args.check) < 1:
        ap.error("parts, workers and check must be positive")
    t0 = time.time()
    key = "|".join(lm_train.sha256_file(p) for p in (sessions, args.tokenizer, lm_train.ROOT / "scripts" / "lm_tokenizer.py"))
    index, _ = lm_train.index_sessions(sessions)
    offsets = [o for _, o in index.get("train", [])]
    print(json.dumps({"stage": "indexed", "train_sessions": len(offsets), "seconds": round(time.time() - t0)}), flush=True)
    size = -(-len(offsets) // args.parts)
    if not offsets:
        ap.error("no training sessions")
    # Bind reusable parts to the exact ordered session offsets and partition layout.
    layout = hashlib.sha256(f"{key}|{lm_train.TokenCache.VERSION}|{args.parts}|{size}".encode())
    layout.update(np.asarray(offsets, dtype="<i8").tobytes())
    tmp = args.corpus / "token_cache_parts" / layout.hexdigest()
    tmp.mkdir(parents=True, exist_ok=True)
    jobs = [(str(sessions), str(args.tokenizer), offsets[i:i + size], tmp / f"part{n:03d}")
            for n, i in enumerate(range(0, len(offsets), size))]
    todo = [j for j in jobs if not j[3].with_suffix(".meta.json").exists()]  # resumable
    done = len(jobs) - len(todo)
    with multiprocessing.Pool(args.workers) as pool:
        for _ in pool.imap_unordered(work, todo):
            done += 1
            print(json.dumps({"stage": "tokenizing", "parts": f"{done}/{len(jobs)}",
                              "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
    # Join: token and message offsets shift by what came before; each part's sess_msg starts with its own 0.
    parts = [j[3] for j in jobs]
    n_tokens = sum(np.load(p.with_suffix(".tokens.npy"), mmap_mode="r").shape[0] for p in parts)
    n_msgs = sum(np.load(p.with_suffix(".msg_end.npy"), mmap_mode="r").shape[0] for p in parts)
    tokens = np.lib.format.open_memmap(tmp / "tokens_all.npy", mode="w+", dtype=np.uint16, shape=(n_tokens,))
    msg_end, sess_msg = np.empty(n_msgs, dtype=np.int64), [np.zeros(1, dtype=np.int64)]
    meta = {"years": [], "channels": [], "days": [], "mentions": {}}
    at_tok = at_msg = at_sess = 0
    for p in parts:
        t = np.load(p.with_suffix(".tokens.npy"), mmap_mode="r")
        m = np.load(p.with_suffix(".msg_end.npy"))
        s = np.load(p.with_suffix(".sess_msg.npy"))
        tokens[at_tok:at_tok + len(t)] = t
        msg_end[at_msg:at_msg + len(m)] = m + at_tok
        sess_msg.append(s[1:] + at_msg)
        pm = json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))
        for k in ("years", "channels", "days"):
            meta[k].extend(pm[k])
        meta["mentions"].update({str(int(k) + at_sess): v for k, v in pm["mentions"].items()})
        at_tok, at_msg, at_sess = at_tok + len(t), at_msg + len(m), at_sess + len(pm["years"])
    del t  # Windows can't delete a part file while a memory map of it is open
    tokens.flush()
    cache = lm_train.TokenCache(tokens, msg_end, np.concatenate(sess_msg), meta)
    candidate = tmp / "candidate.npz"
    cache.save(candidate, key)
    del cache, tokens
    # Check: lm_train's own loader accepts it, and random sessions match a one-process build exactly.
    loaded = lm_train.TokenCache.load(candidate, key)
    if loaded is None:
        raise ValueError("lm_train would not accept this cache")
    rng = random.Random(0)
    picks = sorted(rng.sample(range(len(offsets)), min(args.check, len(offsets))))
    ref = lm_train.TokenCache.build(sessions, [offsets[i] for i in picks], Tokenizer.load(args.tokenizer))
    for r, i in enumerate(picks):
        a = loaded.tokens[loaded.msg_end[loaded.sess_msg[i] - 1] if loaded.sess_msg[i] else 0:
                          loaded.msg_end[loaded.sess_msg[i + 1] - 1]]
        b = ref.tokens[ref.msg_end[ref.sess_msg[r] - 1] if ref.sess_msg[r] else 0: ref.msg_end[ref.sess_msg[r + 1] - 1]]
        if (not np.array_equal(a, b) or loaded.message_count(i) != ref.message_count(r)
                or loaded.days[i] != ref.days[r]):
            raise ValueError(f"session {i} differs")
    candidate.replace(out)
    print(json.dumps({"stage": "done", "file": str(out), "gb": round(out.stat().st_size / 1e9, 2), "tokens": n_tokens,
                      "sessions": len(offsets), "checked": len(picks), "minutes": round((time.time() - t0) / 60, 1)}))
    del loaded
    gc.collect()
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    main()
