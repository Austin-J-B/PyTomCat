"""Live page for following TomCat LM trial runs: loss curves and sample lines.

Serves http://127.0.0.1:8765 on this machine only. The page polls every few
seconds. Loss comes from cache/tomcat_lm/trials/*.log; sample lines are made
on the CPU from the newest checkpoint each time one is saved. Samples are
model text learned from private member chat, so the server listens on
localhost only and nothing is sent anywhere.

    python scripts/lm_watch.py
"""
from __future__ import annotations

import json
import hashlib
import math
import random
import re
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402

import lm_photo_output  # noqa: E402
import lm_sample  # noqa: E402
from lm_tokenizer import Tokenizer  # noqa: E402

TRIALS = Path("cache/tomcat_lm/trials")
TOKENIZERS = Path("cache/tomcat_lm/corpus")
PORT = 8765
STATE = {"samples": [], "sampled": None, "error": None}
CHAT_LOCK = threading.Lock()
CHAT_MODEL = {"key": None, "model": None, "tokenizer": None, "step": None}


def checkpoints():
    """Only expose checkpoints belonging to local trial directories."""
    if not TRIALS.is_dir():
        return {}
    root = TRIALS.resolve()
    found = {}
    for run in TRIALS.iterdir():
        if not run.is_dir() or not run.resolve().is_relative_to(root):
            continue
        candidates = [run / name for name in ("model.pt", "checkpoint.pt") if (run / name).is_file()]
        if candidates:
            found[run.name] = max(candidates, key=lambda p: p.stat().st_mtime)
    return found


def checkpoint_tokenizer(settings, tokenizer_path=None):
    """Resolve original or derived vocabularies by hash for chat and previews."""
    run_settings = settings.get("run_settings") or {}
    config = run_settings.get("config", settings.get("config", {}))
    hashes = run_settings.get("input_sha256", settings.get("input_sha256", {}))
    expected_hash = hashes.get("tokenizer")
    candidates = []
    custom_path = tokenizer_path or settings.get("tokenizer_path") or run_settings.get("tokenizer_path")
    tokenizer_paths = [] if tokenizer_path else [TOKENIZERS / f"tokenizer_{n}.json" for n in (2000, 4000, 6000)]
    if custom_path:
        candidate = Path(custom_path).resolve()
        if not candidate.is_relative_to(TRIALS.parent.resolve()):
            raise ValueError("Checkpoint tokenizer must remain in the private TomCat cache.")
        tokenizer_paths.append(candidate)
    for candidate in dict.fromkeys(tokenizer_paths):
        if not candidate.is_file():
            continue
        if expected_hash and hashlib.sha256(candidate.read_bytes()).hexdigest() != expected_hash:
            continue
        tokenizer = Tokenizer.load(candidate)
        if len(tokenizer.vocab) == config.get("vocab_size"):
            candidates.append(tokenizer)
    if len(candidates) != 1:
        raise ValueError("Could not find the matching tokenizer for this checkpoint.")
    return candidates[0]


def chat_model(run_name, available=None, tokenizer_path=None):
    """Load an allowed local checkpoint on CPU and reuse it until its file changes."""
    available = checkpoints() if available is None else available
    if not available:
        raise ValueError("No trained checkpoints are available yet.")
    if run_name == "latest":
        run_name = max(available, key=lambda name: available[name].stat().st_mtime)
    if run_name not in available:
        raise ValueError("That trial is no longer available; choose another model.")
    path = available[run_name]
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, tokenizer_path)
    if CHAT_MODEL["key"] != key:
        settings = torch.load(path, map_location="cpu", weights_only=False)
        tokenizer = checkpoint_tokenizer(settings, tokenizer_path)
        model, step = lm_sample.load_model(path, tokenizer, torch.device("cpu"))
        CHAT_MODEL.update(key=key, model=model, tokenizer=tokenizer, step=step)
    return run_name, CHAT_MODEL["model"], CHAT_MODEL["tokenizer"], CHAT_MODEL["step"]


CHAT_CANDIDATES, CHAT_TEMPERATURE, CHAT_TOP_P = 8, 0.6, 0.9
# Subtracted from a candidate's per-token gain, times the share of its content words the bot already said in
# this chat. The gain alone loves repeats (once the bot said "Bellay", "Or the Bellay" is very likely given the
# chat), which gave AJ "Bellay" / "Melvin" loops on 2026-11-21. Replaying those chats (6 seeds x 12 bot turns),
# picks reusing a bot word: SynStray 51/72 at 0, 29 at 1, 12 at 2, 3 at 4; SpinG0 16 / 7 / 1 / 0. 4 tilts toward
# "idk" / "oh", so 2.
REPEAT_PENALTY = 2.0
STOPWORDS = frozenset(
    "the and you your that this what for are was with have not but can its it's just like get got she him her "
    "his they them their there then than too yes yeah yep nah nope lol lmao idk okay any all one how why who "
    "when where out now about our some been from will would could should did does dont don't i'm im".split())


def content_words(text):
    import re
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2 and w not in STOPWORDS]


def repeat_share(text, own_words):
    """Share of the reply's content words that the bot already used in the chat (0 when it has none)."""
    words = content_words(text)
    return sum(w in own_words for w in words) / len(words) if words else 0.0


MEOW_WORD = r"\W*(?:m+e*o+w+|m+r{2,}p*|m+r+p+|nya+|mew+|pur+)\W*"
MEOW_ONLY = re.compile(rf"^{MEOW_WORD}(?:\s+{MEOW_WORD})*$", re.I)
MEOW_BONUS = 2.0  # larger than the usual spread of pick scores, so a meow candidate wins when there is one
MEOW_CANDIDATES = 32  # chat_reply samples at least this many when answering cat sounds


def is_meow(text):
    """True when the text is only cat sounds ("meow", "mrrp", "Meoww!", "nya nya", "purr")."""
    return bool(MEOW_ONLY.match(text.strip()))


def score_candidates(model, tokenizer, prefix, seen_texts, own_texts, generator, n=None, echo_penalty=0.0,
                     recent_texts=(), length_bonus=0.0, judge=None, contrast=0.0, meow_to="", new_cat_penalty=0.0,
                     chat_cats=frozenset(), self_repeat_penalty=0.0):
    """[(score, gain, repeat share, reply tokens, text)] for the usable sampled candidates (see best_of_reply).
    n candidates (default CHAT_CANDIDATES); echo_penalty also subtracts that times the share of the reply's content
    words found in recent_texts (the last 3 chat messages), as in lm_bon_distill's pilot 2 picker; length_bonus adds
    that times ln(words), since per-token gain favors one-word replies (AJ 2026-11-22: "he sure isn't talkative";
    0.5 took distilled BigKahuna's best-of-4 picks from 4.9 to 7.3 words, members 9.3). judge: optional callable
    (list of reply text tokens -> reply judge scores); when given, the judge score / JUDGE_SD replaces the gain in
    the pick (see chat_judge). contrast: sample with context-aware decoding at that strength
    (lm_sample.generate_replies_steered); 1.0 scored +0.48 over plain sampling on the panel (selftrain/steer_bk*).
    meow_to: the message being answered; when it is only cat sounds, candidates that are only cat sounds get MEOW_BONUS
    (AJ 2026-11-22: reward meowing back in the picker). It never applies otherwise, and exact copies stay blocked.
    new_cat_penalty: subtracted when the reply's text names a cat that is not in chat_cats (cats named or shown in
    the chat so far). AJ 2026-11-23: the reviewer picked "Tax Evasion" (a cat) for every "who" question in fresh
    dashboard chats; on graded server moments only ~1% of replies name a cat, so the rule rarely changes a pick.
    self_repeat_penalty: times the share of the reply's content words that repeat within the reply ("soda flavored
    soda" = 1/3); the panel graded such replies 1.18 (some repeats) / 0.93 (heavy) vs 1.87 (none). Replies that
    are only cat sounds are exempt (AJ: it should still meow back when it thinks that's right)."""
    import lm_rerank

    first = next(i for i, t in enumerate(prefix) if lm_sample.is_speaker(t))
    bare = prefix[:first] + [prefix[-1]]
    device = next(model.parameters()).device
    own_words = {w for t in own_texts for w in content_words(t)}
    recent_words = {w for t in recent_texts for w in content_words(t)}
    meow_in = is_meow(meow_to) if meow_to else False
    sample = (lm_sample.generate_replies if not contrast else
              lambda *a: lm_sample.generate_replies_steered(*a, contrast=contrast))
    cands = sample(model, tokenizer, prefix, n or CHAT_CANDIDATES, 80, CHAT_TEMPERATURE,
                   CHAT_TOP_P, lm_sample.chat_banned_ids(tokenizer), generator)
    scored, unique, judged = [], set(), []
    for reply in cands:
        if not reply or len(reply) < 2 or tuple(reply) in unique:
            continue
        unique.add(tuple(reply))
        text_tokens, _ = lm_photo_output.split_generated_photo_tokens(tokenizer, reply)
        text = tokenizer.decode(text_tokens).strip().lower()
        if not text or copy_key(text) in seen_texts:
            continue
        gain = 0.0 if judge is not None else (  # the judge replaces the gain: skip its two passes
            lm_rerank.log_prob(model, tokenizer, prefix, reply, device)
            - lm_rerank.log_prob(model, tokenizer, bare, reply, device)) / len(reply)
        rep = repeat_share(text, own_words)
        echo = repeat_share(text, recent_words) if echo_penalty else 0.0
        # distinct words, so a repetition loop ("nursing. nursing. nursing.") earns no length bonus
        bonus = length_bonus * math.log(max(1, len(set(text.split())))) if length_bonus else 0.0
        if meow_in and is_meow(text):
            bonus += MEOW_BONUS
        if self_repeat_penalty and not is_meow(text):  # "meow meow meow" is a cat sound, not a repetition loop
            words = content_words(text)
            if len(words) > 1:
                bonus -= self_repeat_penalty * (1 - len(set(words)) / len(words))
        if new_cat_penalty and any(t in tokenizer.protected and t not in chat_cats for t in text_tokens):
            bonus -= new_cat_penalty
        scored.append((gain - REPEAT_PENALTY * rep - echo_penalty * echo + bonus, gain, rep, reply, text))
        if text_tokens[:1] == ["<re>"] and len(text_tokens) > 1 and lm_sample.is_speaker(text_tokens[1]):
            text_tokens = text_tokens[2:]
        judged.append(text_tokens + ["<eom>"])
    if judge is not None and scored:
        scored = [(s + j / JUDGE_SD, g, r, reply, text) for (s, g, r, reply, text), j in zip(scored, judge(judged))]
    return scored


def best_of_reply(model, tokenizer, prefix, seen_texts, generator, own_texts=(), n=None, echo_penalty=0.0,
                  recent_texts=(), length_bonus=0.0, judge=None, contrast=0.0, meow_to="", new_cat_penalty=0.0,
                  chat_cats=frozenset(), self_repeat_penalty=0.0):
    """Best of 8 replies sampled at 0.6 / top-p 0.9, by per-token gain from the conversation (log p after the
    real chat minus log p after only the header and reply speaker; lm_rerank.py's score), minus REPEAT_PENALTY
    times the share of the reply's content words the bot already said (own_texts). On the scorecard's 300
    held-out moments the judge panel passed 24% of SpinG0's replies picked by gain alone vs 10% for one sample
    at 0.8 / 0.95 (2026-11-21, sweeps/stage_g/decode_rerank_20261121). Drops replies that copy a chat message.
    Returns reply tokens ending in <eom>, or None when nothing usable came out (caller samples once instead)."""
    if not isinstance(model, torch.nn.Module) or not prefix or not lm_sample.is_speaker(prefix[-1]):
        return None
    scored = score_candidates(model, tokenizer, prefix, seen_texts, own_texts, generator, n, echo_penalty,
                              recent_texts, length_bonus, judge, contrast, meow_to, new_cat_penalty, chat_cats,
                              self_repeat_penalty)
    return max(scored, key=lambda s: s[0])[3] if scored else None


JUDGE_SD = 0.756  # judge_bk's spread over distilled BigKahuna's held-out replies (selftrain/bon_eval_ge1_self)
CHAT_JUDGE = {"key": None, "judge": None}


def chat_judge(path, tokenizer, session_messages, year, spread=JUDGE_SD):
    """Callable scoring reply tokens with the local reply judge (lm_reply_judge.py) as the bot's reply-button reply
    to the user's last message, the format the judge was trained on. The judge stays loaded until its file changes.
    spread: that judge's score spread over model replies; scores are rescaled so score_candidates' / JUDGE_SD gives
    score / spread (judge_mk_v2 grades 0-4 with spread 0.38, judge_bk 0-3 with 0.756)."""
    import lm_reply_judge

    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if CHAT_JUDGE["key"] != key:
        CHAT_JUDGE.update(key=key, judge=lm_reply_judge.load_judge(path, tokenizer, torch.device("cpu")))
    judge = CHAT_JUDGE["judge"]
    judge.tokenizer = tokenizer
    item = {"year": year, "channel": "cats-on-campus", "context": session_messages, "speaker": 2, "re": 1}
    limit, pad = judge.lm.cfg.max_length, tokenizer.id["<pad>"]

    def score(replies):
        examples = []
        for reply in replies:
            ids, start, end = lm_reply_judge.encode(tokenizer, item, reply, limit)
            examples.append({"ids": ids, "start": start, "end": end, "item": item, "reply": reply})
        with torch.inference_mode():
            scores = lm_reply_judge.predict(judge, examples, torch.device("cpu"), pad, size=len(examples))
        return [x * JUDGE_SD / spread for x in scores]
    return score


# Replies that exactly copy any chat message are dropped (no parroting). A short-message exception (so it could meow
# back) was tried on 2026-11-22 and removed the same day: it let the model echo things like "Ok, describe one", and AJ
# doesn't want meowing back at the cost of anything else.
def copy_key(text):
    """Text as the copy check compares it: lower case, punctuation and spacing ignored ("Ok, describe one." matches
    "ok describe one")."""
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def copy_blocked_texts(messages):
    """copy_key of every chat message: a reply may not repeat any of them."""
    return {copy_key(m["text"]) for m in messages}


def meow_variation(model, tokenizer, prefix, sound, blocked, generator, n=16):
    """AJ 2026-11-28: when every try only copied a member's cat sound, start the reply with that sound and let the
    model finish it its own way ("meow :3", "meoww", "meow meow"). Prefers a finish that is still only cat sounds.
    Reply tokens ending in <eom>, or None when every finish was still a copy. Only on chat_reply's fallback path."""
    start = tokenizer.tokens(copy_key(sound))
    outs = [r for r in lm_sample.generate_replies(model, tokenizer, list(prefix) + start, n, 40, 0.8, 0.95,
                                                  lm_sample.chat_banned_ids(tokenizer), generator) if r]
    fresh = []
    for r in outs:
        text = tokenizer.decode(start + [t for t in r if t != "<eom>"]).strip()
        if copy_key(text) not in blocked:
            fresh.append((not is_meow(text), start + r))
    return min(fresh, key=lambda f: f[0])[1] if fresh else None


def chat_reply(payload, *, available=None, tokenizer_path=None, settings=None):
    """settings: optional {run name: {"candidates": n, "echo_penalty": x, "length_bonus": y, "judge": path,
    "header": {"channel": c, "year": y}, "contrast": a, "judge_sd": sd, "new_cat_penalty": p,
    "self_repeat_penalty": r, "grade_tag": t}} for per-model picking; with "judge", the local reply judge replaces the
    gain (chat_judge). "header" sets the chat's channel and year (default cats-on-campus, this year), e.g. the
    "public" channel an English-only stage 0 model trained on."""
    if not isinstance(payload, dict):
        raise ValueError("Expected a chat request.")
    run_name = payload.get("run", "latest")
    messages = payload.get("messages")
    if not isinstance(run_name, str) or not isinstance(messages, list) or not 1 <= len(messages) <= 20:
        raise ValueError("Send one to twenty chat messages.")
    if any(not isinstance(m, dict) or m.get("role") not in ("user", "assistant")
           or not isinstance(m.get("text"), str) or len(m["text"]) > 2000
           or (not m["text"].strip() and not (m.get("role") == "assistant" and (m.get("photo") or m.get("img"))))
           or (m.get("photo") is not None and (not isinstance(m["photo"], list) or len(m["photo"]) > 8
               or any(not isinstance(cat, str) for cat in m["photo"])))
           or (m.get("img") is not None and not isinstance(m["img"], bool))
           for m in messages):
        raise ValueError("Each message must contain at most 2,000 characters of text.")
    if messages[-1]["role"] != "user":
        raise ValueError("The last message must be yours.")
    with CHAT_LOCK:
        run_name, model, tokenizer, step = chat_model(run_name, available, tokenizer_path)
        if any(cat not in tokenizer.protected for m in messages for cat in (m.get("photo") or [])):
            raise ValueError("A photo references an unknown cat.")
        session_messages = []
        for m in messages:
            item = {"s": 1 if m["role"] == "user" else 2, "text": m["text"]}
            if m.get("photo"):
                item["photo"] = m["photo"]
            elif m.get("img"):
                item["img"] = True
            session_messages.append(item)
        pick = (settings or {}).get(run_name, {})
        if getattr(model, "int8", None) and not pick.get("int8"):  # same file cached as int8 for another entry
            CHAT_MODEL["key"] = None
            run_name, model, tokenizer, step = chat_model(run_name, available, tokenizer_path)
        if pick.get("int8") and getattr(model, "int8", None) != pick["int8"]:  # Nerman int8 (lm_nerman_quant.py)
            import lm_nerman_quant
            model = lm_nerman_quant.int8_model(model, tokenizer, pick["int8"])
            CHAT_MODEL["model"] = model
        header = pick.get("header") or {}
        session = {"year": header.get("year", datetime.now().year), "channel": header.get("channel", "cats-on-campus"),
                   "msgs": session_messages}
        reply_format = getattr(model, "reply_format", None)
        if reply_format:
            from lm_exact_replies import chat_prefix
            prefix = chat_prefix(tokenizer, session, 2, model.cfg.max_length,
                                 reply_format["response_reserve"])
        else:
            prefix = tokenizer.session_tokens(session, tags=True)[:-1] + ["<s2>"]
            if pick.get("reply_button"):  # answer with Discord's reply button on the user's last message
                prefix += ["<re>", "<s1>"]
        if pick.get("grade_tag"):  # grade-conditioned model (lm_grade_cond.py): hidden top tag after the header
            from lm_grade_cond import with_tag
            prefix = with_tag(prefix, pick["grade_tag"])
        generator = torch.Generator().manual_seed(random.SystemRandom().randrange(1 << 63))
        judge = (chat_judge(pick["judge"], tokenizer, session_messages, session["year"],
                            pick.get("judge_sd", JUDGE_SD))
                 if pick.get("judge") else None)
        if pick.get("picker"):  # Nerman's picker distilled from the 1.7B judge (lm_nerman_picker.py)
            import lm_nerman_picker
            judge = lm_nerman_picker.live_judge(pick["picker"], model, tokenizer, prefix,
                                                [m["text"] for m in messages], JUDGE_SD)
        blocked = copy_blocked_texts(messages)
        chat_cats = frozenset()
        if pick.get("new_cat_penalty"):
            chat_cats = frozenset(t for m in messages for t in tokenizer.tokens(m["text"]) if t in tokenizer.protected
                                  ) | {c for m in messages for c in (m.get("photo") or [])}
        cat_rule = {"new_cat_penalty": pick.get("new_cat_penalty", 0.0), "chat_cats": chat_cats,
                    "self_repeat_penalty": pick.get("self_repeat_penalty", 0.0)}
        candidates = pick.get("candidates")
        if is_meow(messages[-1]["text"]):  # more tries at a cat-sound reply for the meow bonus to pick
            candidates = max(candidates or CHAT_CANDIDATES, MEOW_CANDIDATES)
        new = best_of_reply(model, tokenizer, prefix, blocked, generator,
                            [m["text"] for m in messages if m["role"] == "assistant"], candidates,
                            pick.get("echo_penalty", 0.0), [m["text"] for m in messages[-3:]],
                            pick.get("length_bonus", 0.0), judge, pick.get("contrast", 0.0),
                            messages[-1]["text"], **cat_rule)
        if new is None and pick.get("candidates"):  # every few-sample candidate was a repeat: try a full batch
            new = best_of_reply(model, tokenizer, prefix, blocked, generator,
                                [m["text"] for m in messages if m["role"] == "assistant"], CHAT_CANDIDATES,
                                pick.get("echo_penalty", 0.0), [m["text"] for m in messages[-3:]],
                                pick.get("length_bonus", 0.0), judge, pick.get("contrast", 0.0),
                                messages[-1]["text"], **cat_rule)
        if new is None and is_meow(messages[-1]["text"]):
            new = meow_variation(model, tokenizer, prefix, messages[-1]["text"], blocked, generator)
        tries = 0
        while new is None:  # last resort: single samples, still no copies of the chat
            if tries == 5:
                raise ValueError("The model only repeated the chat. Try again.")
            tries += 1
            new = lm_sample.generate(model, tokenizer, prefix, torch.device("cpu"), 1, 80, 0.8, 0.95,
                                     lm_sample.chat_banned_ids(tokenizer), generator)
            tried, _ = lm_photo_output.split_generated_photo_tokens(tokenizer, new)
            if tried[:1] == ["<re>"] and len(tried) > 1 and lm_sample.is_speaker(tried[1]):
                tried = tried[2:]
            if copy_key(tokenizer.decode(tried)) in blocked:
                new = None
        text_tokens, photos = lm_photo_output.split_generated_photo_tokens(tokenizer, new)
        if text_tokens[:1] == ["<re>"] and len(text_tokens) > 1 and lm_sample.is_speaker(text_tokens[1]):
            text_tokens = text_tokens[2:]
        text = tokenizer.decode(text_tokens).strip()
        photo = list(photos[0]) if photos else []
        img = "<img>" in new and not photo
        reply = text + (" [photo of " + ", ".join(photo) + "]" if photo else " [image]" if img else "")
        if not reply:
            raise ValueError("The model did not produce a reply. Try again.")
        message = {"role": "assistant", "text": text}
        if photo:
            message["photo"] = photo
        elif img:
            message["img"] = True
        return {"reply": reply, "message": message, "run": run_name, "step": step}


def read_log(path: Path) -> dict:
    loss, events = [], []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "train_loss" in row and "seconds" in row:
            loss.append([round(row["seconds"] / 60, 3), round(row["train_loss"], 4), row.get("step")])
        else:
            events.append(row)
    evaluation = None
    report_path = path.with_suffix("") / "report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            evaluation = {"step": report.get("steps"),
                "text_bits_per_byte": report.get("byte_validation", {}).get("bits_per_utf8_byte"),
                "reply_nats_per_token": report.get("reply_validation", {}).get("overall", {})
                    .get("nats_per_target_token", {}).get("marked")}
        except (OSError, json.JSONDecodeError):
            pass  # A writer may be replacing the development report.
    return {"name": path.stem, "loss": loss, "events": events[-12:],
            "updated": path.stat().st_mtime, "evaluation": evaluation}


def newest_checkpoint():
    found = []
    for run in TRIALS.iterdir():
        for name in ("checkpoint.pt", "model.pt"):
            if run.is_dir() and (run / name).exists():
                found.append(((run / name).stat().st_mtime, run, run / name))
    return max(found) if found else None


def sampler() -> None:
    seen = None
    rng = random.Random()
    while True:
        try:
            hit = newest_checkpoint()
            if hit and (hit[1], hit[0]) != seen and time.time() - hit[0] > 3:
                mtime, run, file = hit
                settings = torch.load(file, map_location="cpu", weights_only=False)
                tokenizer = checkpoint_tokenizer(settings)
                del settings
                model, step = lm_sample.load_model(file, tokenizer, torch.device("cpu"))
                channels = [t[2:-1] for t in tokenizer.vocab if t.startswith("<#") and t.endswith(">")]
                cats = sorted(tokenizer.protected)
                banned = lm_sample.banned_ids(tokenizer)
                gen = torch.Generator().manual_seed(rng.randrange(1 << 30))
                out = []
                for _ in range(4):
                    channel = rng.choice(channels) if channels else "general"
                    cat = rng.choice(cats) if cats and rng.random() < 0.5 else None
                    session = {"year": 2026, "channel": channel, "msgs": []}
                    prefix = tokenizer.session_tokens(session, tags=True, known_cats=[cat] if cat else None)[:-1]
                    new = lm_sample.generate(model, tokenizer, prefix, torch.device("cpu"), 5, 110, 0.8, 0.95,
                                             banned, gen)
                    out.append({"channel": channel, "cat": cat, "prompt": " ".join(prefix),
                                "lines": lm_sample.render(tokenizer, new)})
                STATE.update(samples=out, sampled={"run": run.name, "step": step, "file": file.name,
                                                   "at": time.strftime("%H:%M:%S")}, error=None)
                seen = (run, mtime)
        except Exception as exc:  # keep the page alive; show the problem instead
            STATE["error"] = f"{type(exc).__name__}: {exc}"
        time.sleep(10)


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>TomCat LM live</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#fbfbfa;--card:#fff;--ink:#1d1d1f;--muted:#6e6e73;--line:#e6e6e6;--a:#2a6fdb;--b:#e0782b;--c:#1f9e74;--d:#b8489c}
@media (prefers-color-scheme:dark){:root{--bg:#161618;--card:#1f1f22;--ink:#ececf0;--muted:#9a9aa2;--line:#33333a;--a:#6ea0ff;--b:#f0a060;--c:#4cc79d;--d:#e07fc8}}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0 0 4px}.muted{color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-top:14px}
.runs{display:flex;gap:14px;flex-wrap:wrap}.run{min-width:180px}.big{font-size:26px;font-weight:600}
svg text{fill:var(--muted);font-size:11px}.grid{stroke:var(--line)}
.sample{border-top:1px solid var(--line);padding:8px 0}.sample:first-child{border-top:0}
.who{color:var(--muted);font-variant-numeric:tabular-nums}.tag{font-size:12px;color:var(--muted)}
code{font:12px ui-monospace,monospace;background:var(--line);padding:1px 4px;border-radius:4px}
pre{white-space:pre-wrap;margin:0;font:12px ui-monospace,monospace;color:var(--muted)}
.chat-head{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.chat-head strong{font-size:15px}
.chat-log{height:220px;overflow-y:auto;margin:12px 0;padding:8px;border:1px solid var(--line);border-radius:8px}
.chat-empty{color:var(--muted);padding:8px}.chat-msg{margin:8px 0;white-space:pre-wrap;overflow-wrap:anywhere}
.chat-name{display:block;font-size:12px;color:var(--muted);font-weight:600}.chat-form{display:flex;gap:8px;align-items:flex-end}
textarea,select,button{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:7px;padding:8px}
textarea{resize:vertical;min-height:42px;max-height:140px;flex:1}button{cursor:pointer}button:disabled{opacity:.5;cursor:wait}
.primary{background:var(--a);color:#fff;border-color:transparent;font-weight:600}.chat-status{min-height:18px;margin-top:4px}
#tip{position:fixed;pointer-events:none;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 8px;font-size:12px;display:none}
</style></head><body><main>
<h1>TomCat LM live</h1><div class="muted" id="status">loading…</div>
<div class="card"><div class="chat-head"><strong>Chat with TomCat</strong><label for="chat-model" class="muted">Model</label>
<select id="chat-model"><option value="latest">Latest checkpoint</option></select><button id="chat-clear" type="button">New chat</button></div>
<div id="chat-log" class="chat-log" aria-live="polite"><div class="chat-empty">Send a message to try a local checkpoint.</div></div>
<form id="chat-form" class="chat-form"><textarea id="chat-input" maxlength="2000" rows="2" placeholder="Message TomCat…" aria-label="Message TomCat"></textarea>
<button id="chat-send" class="primary" type="submit">Send</button></form>
<div id="chat-status" class="tag chat-status">Enter to send · Shift+Enter for a new line</div></div>
<div class="card"><div class="runs" id="runs"></div></div>
<div class="card"><div class="muted" style="margin-bottom:6px">Training loss (smoothed; faint = raw). Runs with different objectives need held-out evaluation for comparison.</div><svg id="chart" width="100%" height="320"></svg></div>
<div class="card"><div class="muted" id="sampinfo">Sample lines</div>
<div class="tag" style="margin:4px 0 8px">The model is given only the header: <code>&lt;bos&gt;</code> (start), the year, the channel tag and, sometimes, a <code>&lt;cats&gt;</code> tag naming a cat discussed earlier. Every message, including the first, is generated. <b>s1–s8</b> are anonymous speaker slots: each person in a conversation gets a number, in order of first message (a ninth person wraps back to s1), so the same number means the same person within one sample. Training windows start mid-conversation, which is why a sample can open with s4 replying to s2. “(to s2)” is a Discord reply to s2’s message.</div>
<div id="samples"></div></div>
<div class="card"><div class="muted">Latest events (validation, quiz, stages)</div><pre id="events"></pre></div>
</main><div id="tip"></div>
<script>
const COLORS=['var(--a)','var(--b)','var(--c)','var(--d)'];
const esc=s=>String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let CHAT=[];
function addChat(who,text){const box=document.getElementById('chat-log');const empty=box.querySelector('.chat-empty');if(empty)empty.remove();
  const item=document.createElement('div'),name=document.createElement('span'),body=document.createElement('span');
  item.className='chat-msg';name.className='chat-name';name.textContent=who;body.textContent=text;
  item.append(name,body);box.append(item);box.scrollTop=box.scrollHeight}
function updateModels(models){const select=document.getElementById('chat-model'), current=select.value;
  const names=['latest',...models];if(JSON.stringify(names)===JSON.stringify([...select.options].map(o=>o.value)))return;
  select.replaceChildren();for(const name of names){const o=document.createElement('option');o.value=name;o.textContent=name==='latest'?'Latest checkpoint':name;select.append(o)}
  select.value=names.includes(current)?current:'latest'}
const form=document.getElementById('chat-form'),input=document.getElementById('chat-input'),send=document.getElementById('chat-send'),clear=document.getElementById('chat-clear'),chatStatus=document.getElementById('chat-status');
input.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();form.requestSubmit()}});
clear.addEventListener('click',()=>{CHAT=[];document.getElementById('chat-log').innerHTML='<div class="chat-empty">Send a message to try a local checkpoint.</div>';chatStatus.textContent='Enter to send · Shift+Enter for a new line';input.focus()});
form.addEventListener('submit',async e=>{e.preventDefault();const text=input.value.trim();if(!text||send.disabled)return;
  addChat('You',text);input.value='';const messages=[...CHAT,{role:'user',text}].slice(-20);send.disabled=clear.disabled=true;chatStatus.textContent='TomCat is thinking…';
  try{const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({run:document.getElementById('chat-model').value,messages})});
    const data=await res.json();if(!res.ok)throw new Error(data.error||'Could not generate a reply');
    addChat('TomCat',data.reply);CHAT=[...messages,data.message].slice(-19);chatStatus.textContent=`${data.run} · step ${data.step}`;
  }catch(err){addChat('Error',err.message);chatStatus.textContent='Try again';input.value=text}
  finally{send.disabled=clear.disabled=false;input.focus()}});
function smooth(v,k=25){let o=[],s=0;for(let i=0;i<v.length;i++){s+=v[i];if(i>=k)s-=v[i-k];o.push(s/Math.min(i+1,k))}return o}
let RUNS=[];
function draw(){
  const svg=document.getElementById('chart'),W=svg.clientWidth,H=320,L=44,R=90,T=10,B=28;
  const all=RUNS.flatMap(r=>r.loss);if(!all.length){svg.innerHTML='';return}
  const xmax=Math.max(...all.map(p=>p[0]),1),sm=RUNS.flatMap(r=>smooth(r.loss.map(p=>p[1])));
  const ymin=Math.floor(Math.min(...sm)*2)/2-0.25,ymax=Math.min(Math.max(...sm),7.5);
  const X=x=>L+(W-L-R)*x/xmax,Y=y=>T+(H-T-B)*(1-(Math.min(y,ymax)-ymin)/(ymax-ymin));
  let h='';
  for(let y=Math.ceil(ymin*2)/2;y<=ymax;y+=0.5)h+=`<line class="grid" x1="${L}" x2="${W-R}" y1="${Y(y)}" y2="${Y(y)}"/><text x="${L-6}" y="${Y(y)+4}" text-anchor="end">${y.toFixed(1)}</text>`;
  const step=xmax>40?10:xmax>10?5:1;
  for(let x=0;x<=xmax;x+=step)h+=`<text x="${X(x)}" y="${H-8}" text-anchor="middle">${x}m</text>`;
  RUNS.forEach((r,i)=>{if(!r.loss.length)return;const c=COLORS[i%4],s=smooth(r.loss.map(p=>p[1]));
    h+=`<polyline fill="none" stroke="${c}" stroke-opacity=".2" stroke-width="1" points="${r.loss.map(p=>X(p[0])+','+Y(p[1])).join(' ')}"/>`;
    h+=`<polyline fill="none" stroke="${c}" stroke-width="2" points="${r.loss.map((p,j)=>X(p[0])+','+Y(s[j])).join(' ')}"/>`;
    const last=r.loss.length-1;h+=`<text x="${X(r.loss[last][0])+6}" y="${Y(s[last])+4}" style="fill:var(--ink)">${esc(r.name)} ${s[last].toFixed(2)}</text>`});
  svg.innerHTML=h;
  svg.onmousemove=e=>{const b=svg.getBoundingClientRect(),x=(e.clientX-b.left-L)/(W-L-R)*xmax,tip=document.getElementById('tip');
    let rows=RUNS.map((r,i)=>{if(!r.loss.length)return'';let j=r.loss.findIndex(p=>p[0]>=x);if(j<0)j=r.loss.length-1;const s=smooth(r.loss.map(p=>p[1]));
      return `<div><span style="color:${COLORS[i%4]}">■</span> ${esc(r.name)}: ${s[j].toFixed(3)} <span class="muted">step ${r.loss[j][2]}</span></div>`}).join('');
    tip.innerHTML=`<div class="muted">${x.toFixed(1)} min</div>`+rows;tip.style.display='block';tip.style.left=e.clientX+12+'px';tip.style.top=e.clientY+12+'px'};
  svg.onmouseleave=()=>document.getElementById('tip').style.display='none';
}
async function tick(){
  try{
    const d=await (await fetch('/api')).json();RUNS=d.runs;updateModels(d.models||[]);draw();
    const now=Date.now()/1000;
    document.getElementById('runs').innerHTML=d.runs.map((r,i)=>{const l=r.loss[r.loss.length-1];const live=now-r.updated<60;
      const e=r.evaluation,metrics=e?[e.text_bits_per_byte==null?'':`text ${e.text_bits_per_byte.toFixed(3)} bits/byte`,e.reply_nats_per_token==null?'':`reply ${e.reply_nats_per_token.toFixed(3)} nats`].filter(Boolean).join(' · '):'';
      return `<div class="run"><div><span style="color:${COLORS[i%4]}">■</span> <b>${esc(r.name)}</b> <span class="tag">${live?'● training':'finished / idle'}</span></div>
      <div class="big">${l?smooth(r.loss.map(p=>p[1])).pop().toFixed(2):'—'}</div><div class="muted">${l?`step ${l[2]} · ${l[0].toFixed(1)} min elapsed`:'starting…'}</div>
      ${metrics?`<div class="tag">Held-out: ${esc(metrics)}<br>lower is better · evaluated at step ${e.step}</div>`:''}</div>`}).join('');
    document.getElementById('status').textContent='updated '+new Date().toLocaleTimeString()+(d.error?' · sampler error: '+d.error:'');
    if(d.sampled){document.getElementById('sampinfo').textContent=`Sample lines from ${d.sampled.run}, step ${d.sampled.step} (${d.sampled.file}, made ${d.sampled.at}; refresh on each new checkpoint)`;
      document.getElementById('samples').innerHTML=d.samples.map(s=>`<div class="sample"><div class="tag">fed in: <code class="prompt">${esc(s.prompt||'')}</code> &nbsp;→ everything below is written by the model</div>`+
        s.lines.map(l=>{const k=l.indexOf(': ');return `<div><span class="who">${esc(l.slice(0,k))}</span>: ${esc(l.slice(k+2))}</div>`}).join('')+'</div>').join('')}
    document.getElementById('events').textContent=d.runs.flatMap(r=>r.events.map(e=>r.name+'  '+JSON.stringify(e))).slice(-14).join('\n');
  }catch(e){document.getElementById('status').textContent='server not reachable: '+e}
}
tick();setInterval(tick,4000);addEventListener('resize',draw);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api":
            runs = [read_log(p) for p in sorted(TRIALS.glob("*.log"))]
            return self.send_json(200, {"runs": runs, "models": sorted(checkpoints()), **STATE})
        if self.path not in ("/", "/index.html"):
            return self.send_json(404, {"error": "Not found"})
        body, kind = PAGE.encode(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/chat":
            return self.send_json(404, {"error": "Not found"})
        origin = self.headers.get("Origin")
        if origin:
            try:
                parsed = urlparse(origin)
                local = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost") and parsed.port == PORT
            except ValueError:
                local = False
            if not local:
                return self.send_json(403, {"error": "This endpoint is available from the local page only."})
        if self.headers.get_content_type() != "application/json":
            return self.send_json(415, {"error": "Expected a JSON request."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError("Chat request is empty or too large.")
            payload = json.loads(self.rfile.read(size).decode("utf-8"))
            result = chat_reply(payload)
        except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
            return self.send_json(400, {"error": str(exc)})
        except Exception as exc:  # Keep the local dashboard usable if inference fails.
            return self.send_json(500, {"error": f"Could not generate a reply: {type(exc).__name__}"})
        self.send_json(200, result)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    torch.set_num_threads(2)
    threading.Thread(target=sampler, daemon=True).start()
    print(f"http://127.0.0.1:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
