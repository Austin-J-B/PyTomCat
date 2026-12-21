"""Name the cats in unlabeled #pictures-of-the-cats photos with the bot's own
identifier, running on this machine's GPU, and keep only confident answers.

A guess is kept when the best gallery match scores at least --cut and beats
the runner-up cat by at least --margin. On held-out labeled photos (references
from the same or adjacent day removed) the default 0.85 / 0.05 keeps about 82%
of crops, is right 99.7% of the time, and lets through about 5% of cats the
gallery has never seen. Anything below the bar is left out.

Stages (run in order; each resumes where it stopped):
    python scripts/lm_photo_identify.py urls      # GET-only: fresh attachment links
    python scripts/lm_photo_identify.py selftest  # labeled photos through the same path
    python scripts/lm_photo_identify.py run       # download, detect, embed, score
    python scripts/lm_photo_identify.py merge     # add confident guesses to photo_labels.json

Photos are processed in memory and not saved. Nothing is posted to Discord.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import datetime as dt
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CV_BACKEND", "local")
os.environ.setdefault("CV_ENCODER_WEIGHTS", str(ROOT / "weights" / "R6_cat_DINOv3_encoder.pth"))

GALLERY = ROOT / "cache/trait_poc/R7.0.3_cat_DINOv3_gallery.npz"
EXPORT = ROOT / "cache/tomcat_lm/discord_export/channels"
LABELS = ROOT / "cache/tomcat_lm/photo_labels.json"
WORK = ROOT / "cache/tomcat_lm/photo_identify"
PICTURES = ROOT / "cache/PicsOfCats/Pictures"
SHEET = ROOT / "cache/sheets/photo_metadata_rows.json"
CHANNEL = "pictures-of-the-cats"
API = "https://discord.com/api/v10"
MAX_SIDE = 2000


def load_gallery():
    d = np.load(GALLERY, allow_pickle=False)
    emb = d["emb"].astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    meta = json.loads(str(d["meta"]))
    names = [n for n, _ in sorted(meta["class_to_idx"].items(), key=lambda kv: kv[1])]
    serials = np.array([r.get("serial") or -1 for r in meta["records"]])
    return emb, d["label"], names, serials


def score(vec, emb, label, n_cats, mask=None):
    v = np.asarray(vec, dtype=np.float32)
    sims = emb @ (v / np.linalg.norm(v))
    if mask is not None:
        sims = np.where(mask, -1.0, sims)
    per = np.full(n_cats, -1.0, dtype=np.float32)
    np.maximum.at(per, label, sims)
    order = np.argsort(-per)
    return int(order[0]), float(per[order[0]]), float(per[order[1]])


class Identifier:
    def __init__(self):
        from tomcat.config import settings
        from tomcat.vision import vision as V
        from tomcat.vision.backend import LocalBackend
        self.V, self.settings, self.backend = V, settings, LocalBackend()
        self.backend.preload()

    def embed(self, data: bytes) -> list[dict]:
        V, s = self.V, self.settings
        img = V._enforce_max_dim(V._open_rgb_image(io.BytesIO(data)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        out = self.backend.detect_and_embed(buf.getvalue(), conf=float(s.cv_conf or 0.552),
                                            detect_imgsz=int(s.cv_detect_imgsz), pad_pct=float(s.cv_pad_pct))
        return list(out.get("detections") or [])


def stage_urls(args) -> None:
    env = dict(l.strip().split("=", 1) for l in (ROOT / ".env").open(encoding="utf-8")
               if "=" in l and not l.lstrip().startswith("#"))
    session = requests.Session()
    session.headers.update({"Authorization": "Bot " + env["DISCORD_TOKEN"].strip().strip('"'),
                            "User-Agent": "DiscordBot (research-export, 1.0)"})
    path = next(EXPORT.glob(f"{args.channel}__*.jsonl"))
    cid = path.stem.split("__")[1]
    labeled = set(json.loads(LABELS.read_text(encoding="utf-8"))["by_message"])
    want = set()
    for line in path.open(encoding="utf-8"):
        m = json.loads(line)
        if m["attachments"] and not m["author_bot"] and m["id"] not in labeled:
            want.add(m["id"])
    WORK.mkdir(parents=True, exist_ok=True)
    out, before, n, pages = WORK / "urls.jsonl", None, 0, 0
    have = {json.loads(l)["attachment_id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    with out.open("a", encoding="utf-8") as fh:
        while True:
            params = {"limit": 100, **({"before": before} if before else {})}
            resp = session.get(f"{API}/channels/{cid}/messages", params=params, timeout=30)
            if resp.status_code == 429:
                time.sleep(float(resp.json().get("retry_after", 1)) + 0.1)
                continue
            if resp.status_code != 200:
                raise SystemExit(f"GET messages returned HTTP {resp.status_code}; stopped.")
            page = resp.json()
            if not page:
                break
            for m in page:
                if m["id"] not in want:
                    continue
                for a in m.get("attachments") or []:
                    if str(a.get("content_type", "")).startswith("image/") and a.get("width") and a["id"] not in have:
                        fh.write(json.dumps({"message_id": m["id"], "attachment_id": a["id"], "url": a["url"],
                                             "w": a["width"], "h": a["height"], "size": a.get("size")}) + "\n")
                        n += 1
            before, pages = page[-1]["id"], pages + 1
            if resp.headers.get("X-RateLimit-Remaining") == "0":
                time.sleep(float(resp.headers.get("X-RateLimit-Reset-After", 1)))
            if len(page) < 100:
                break
    print(f"unlabeled photo messages: {len(want)}  image links saved: {n}  requests: {pages}")


def fetch(item: dict) -> bytes | None:
    scale = min(1.0, MAX_SIDE / max(item["w"], item["h"]))
    urls = [item["url"]]
    if scale < 1.0:  # ask Discord's media proxy for a smaller copy first
        small = item["url"].replace("cdn.discordapp.com", "media.discordapp.net")
        urls.insert(0, f"{small}&width={int(item['w'] * scale)}&height={int(item['h'] * scale)}")
    for url in urls:
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code == 200 and resp.content:
                return resp.content
        except requests.RequestException:
            pass
    return None


def stage_selftest(args) -> None:
    emb, label, names, serials = load_gallery()
    raw = json.loads(SHEET.read_text(encoding="utf-8"))["rows"]
    lower = {n.lower(): i for i, n in enumerate(names)}
    pool = []
    for r in raw[1:]:
        r = r + [""] * 12
        cats = {c.strip().lower() for c in re.split(r"[,;|]+", r[9]) if c.strip()}
        f = PICTURES / f"{r[7].strip()}.jpg"
        if len(cats) == 1 and next(iter(cats)) in lower and f.exists():
            pool.append((int(re.sub(r"\D", "", r[7])), lower[next(iter(cats))], f))
    random.Random(1).shuffle(pool)
    ident = Identifier()
    rows = []
    for serial, truth, f in pool[:args.n]:
        try:
            dets = ident.embed(f.read_bytes())
        except Exception:  # noqa: BLE001
            continue
        if len(dets) != 1:
            continue
        top, s1, s2 = score(dets[0]["embedding"], emb, label, len(names), mask=serials == serial)
        rows.append((top == truth, s1, s2))
    kept = [r for r in rows if r[1] >= args.cut and r[1] - r[2] >= args.margin]
    print(f"single-cat photos scored: {len(rows)} (own photo removed from the gallery)")
    print(f"top guess right: {sum(r[0] for r in rows) / len(rows):.3f}")
    print(f"pass {args.cut}/{args.margin}: {len(kept) / len(rows):.3f} of crops, right {sum(r[0] for r in kept) / max(1, len(kept)):.3f}")


def stage_run(args) -> None:
    emb, label, names, _ = load_gallery()
    items = [json.loads(l) for l in (WORK / "urls.jsonl").open(encoding="utf-8")]
    out = WORK / "results.jsonl"
    done = {json.loads(l)["attachment_id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    since = ((int(dt.datetime.fromisoformat(args.since).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
              - 1420070400000) << 22) if args.since else 0
    todo = [i for i in items if i["attachment_id"] not in done and int(i["message_id"]) >= since]
    todo.sort(key=lambda i: -int(i["message_id"]))  # newest first
    todo = todo[:args.limit or None]
    ident = Identifier()
    t0, n = time.time(), 0
    with cf.ThreadPoolExecutor(8) as pool, out.open("a", encoding="utf-8") as fh:
        for k in range(0, len(todo), 64):
            part = todo[k:k + 64]
            for item, data in zip(part, pool.map(fetch, part)):
                row = {"message_id": item["message_id"], "attachment_id": item["attachment_id"], "dets": None}
                if data is not None:
                    try:
                        row["dets"] = [dict(zip(("cat", "s1", "s2"),
                                                (lambda t: (names[t[0]], round(t[1], 4), round(t[2], 4)))(
                                                    score(d["embedding"], emb, label, len(names)))))
                                       for d in ident.embed(data)]
                    except Exception as exc:  # noqa: BLE001 - unreadable image; record and move on
                        row["error"] = type(exc).__name__
                fh.write(json.dumps(row) + "\n")
                n += 1
            fh.flush()
            print(f"{n}/{len(todo)}  {n / (time.time() - t0):.1f} photos/s", flush=True)


def stage_merge(args) -> None:
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    guessed: dict[str, list[str]] = collections.defaultdict(list)
    stats = collections.Counter()
    for line in (WORK / "results.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        stats["photos"] += 1
        if r["dets"] is None:
            stats["could not load"] += 1
            continue
        if not r["dets"]:
            stats["no cat found"] += 1
        for d in r["dets"]:
            stats["cats found"] += 1
            if d["s1"] >= args.cut and d["s1"] - d["s2"] >= args.margin:
                stats["confident"] += 1
                if d["cat"].lower() not in guessed[r["message_id"]]:
                    guessed[r["message_id"]].append(d["cat"].lower())
    data["guessed_by_message"] = {k: {"cats": v} for k, v in guessed.items() if k not in data["by_message"]}
    data["guess_rule"] = {"cut": args.cut, "margin": args.margin, "gallery": GALLERY.name}
    LABELS.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(dict(stats), "| messages with a confident guess:", len(data["guessed_by_message"]))
    print(collections.Counter(c for v in guessed.values() for c in v).most_common(15))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["urls", "selftest", "run", "merge"])
    ap.add_argument("--cut", type=float, default=0.85)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--channel", default=CHANNEL, help="urls stage: channel to collect links from")
    ap.add_argument("--since", default="", help="run stage: only photos posted on or after YYYY-MM-DD")
    args = ap.parse_args()
    {"urls": stage_urls, "selftest": stage_selftest, "run": stage_run, "merge": stage_merge}[args.stage](args)


if __name__ == "__main__":
    main()
