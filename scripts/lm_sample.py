"""Print sample lines from a TomCat LM checkpoint, for reading by eye.

Local research only: output is model text learned from private member chat,
so it goes to the terminal and nowhere else. No Discord integration.

    # five continuations of an empty conversation in a channel
    python scripts/lm_sample.py --model cache/tomcat_lm/RUN --tokenizer cache/tomcat_lm/corpus/tokenizer_4000.json

    # reply to a conversation; "2: text" sets the speaker slot (default 1)
    python scripts/lm_sample.py --model ... --tokenizer ... --cats eraser \
        --prompt "has anyone seen eraser today" --prompt "2: he was at the library"

--model takes a run directory (uses model.pt, or checkpoint.pt mid-run) or a file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path

import torch

import lm_train
import pretrain_ccc_causal as pilot
from lm_tokenizer import Tokenizer


def load_model(path: Path, tokenizer: Tokenizer, device: torch.device):
    if path.is_dir():
        path = path / "model.pt" if (path / "model.pt").exists() else path / "checkpoint.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if "run_settings" in saved:  # a mid-run resumable checkpoint
        config, untied = saved["run_settings"]["config"], saved["run_settings"]["untied"]
    else:
        config, untied = saved["config"], saved.get("output_embeddings") == "untied"
    if config["vocab_size"] != len(tokenizer.vocab):
        raise SystemExit(f"tokenizer has {len(tokenizer.vocab)} tokens but the model expects {config['vocab_size']}")
    model = lm_train.build_model(pilot.CausalConfig(**config), tokenizer.id["<pad>"], untied_output=untied)
    model.load_state_dict(saved["state_dict"])
    model.reply_format = saved.get("reply_format")
    if os.environ.get("LM_LOOPS"):  # looped models: score at another loop count (2026-11-24 loop test)
        model.eval_loops = int(os.environ["LM_LOOPS"])
    return model.to(device).eval(), saved.get("step")


class KVCache:
    """Incremental decoding for pilot.CausalLM: keys and values of the window so far.

    `logits(ids)` returns next-token logits after the window `ids`. It reuses the
    longest prefix it shares with the previous window and runs the model only on
    the rest, so appending one token costs one position instead of the whole
    window. Any change to earlier tokens (a resampled message, or `fit` dropping
    old messages, which shifts every position) just recomputes from the change.
    Numerically the same model as `forward`; only the work is skipped.
    """

    def __init__(self, model):
        cfg, block = model.cfg, model.blocks[0]
        self.model, self.ids = model, []
        p = next(model.parameters())
        self.stack = list(model.blocks) * model.loop_count()  # looped models: one cache slot per (loop, layer)
        # Keys/values are cached per key/value head (fewer than query heads under grouped-query attention).
        shape = (len(self.stack), 1, block.kv_heads, cfg.max_length, cfg.width // block.heads)
        self.k = torch.zeros(shape, dtype=p.dtype, device=p.device)
        self.v = torch.zeros(shape, dtype=p.dtype, device=p.device)
        self.out = model.output.weight if hasattr(model, "output") else model.token.weight
        self.graph = None  # CUDA graph of the one-token step, captured on first use
        self.use_graph = p.device.type == "cuda"

    def _step(self):
        """One appended token at position self.pos, attending to all earlier cached positions.

        Fixed shapes throughout (the whole 256-slot cache with a mask), so it can be
        captured once as a CUDA graph and replayed: one launch per token instead of ~150.
        """
        m, pos = self.model, self.pos
        x = m.embed(self.tok)
        if m.position is not None:
            x = x + m.position(pos)[None]
        factors = (m.rope_cosine.index_select(0, pos), m.rope_sine.index_select(0, pos)) if m.cfg.variant == "modern" else None
        visible = (self.slots <= pos)[None, None, None, :]

        def attend(layer, block, q, k, v):
            if block.modern:
                q, k = pilot.rotary(q, factors), pilot.rotary(k, factors)
            self.k[layer].index_copy_(2, pos, k)
            self.v[layer].index_copy_(2, pos, v)
            return torch.nn.functional.scaled_dot_product_attention(
                q, block.expand_kv(self.k[layer]), block.expand_kv(self.v[layer]), attn_mask=visible)

        x = m.walk(x, attend)
        self.result.copy_(m.head(x[:, -1])[0])

    def _graph_step(self, token: int, position: int) -> torch.Tensor:
        if self.graph is None:
            device = self.k.device
            self.tok = torch.zeros((1, 1), dtype=torch.long, device=device)
            self.pos = torch.zeros(1, dtype=torch.long, device=device)
            self.slots = torch.arange(self.model.cfg.max_length, device=device)
            self.result = torch.zeros(self.out.shape[0], dtype=self.k.dtype, device=device)
            saved = self.k.clone(), self.v.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):  # warm up before capture, as CUDA graphs require
                for _ in range(2):
                    self._step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self._step()
            self.k.copy_(saved[0])  # warm-up and capture wrote slot 0; restore the real cache
            self.v.copy_(saved[1])
        self.tok.fill_(token)
        self.pos.fill_(position)
        self.graph.replay()
        return self.result

    @torch.inference_mode()
    def logits(self, ids: list[int]) -> torch.Tensor:
        m, n = self.model, 0
        limit = min(len(ids), len(self.ids))
        while n < limit and ids[n] == self.ids[n]:
            n += 1
        n = min(n, len(ids) - 1)  # always run at least the last position, for its logits
        if self.use_graph and n == len(ids) - 1 and n == len(self.ids):  # a plain one-token append
            self.ids = list(ids)
            return self._graph_step(ids[-1], n)
        new = torch.tensor([ids[n:]], dtype=torch.long, device=self.k.device)
        width = new.shape[1]
        x = m.embed(new)
        if m.position is not None:
            x = x + m.position(torch.arange(n, n + width, device=new.device))[None]
        factors = (m.rope_cosine[n:n + width], m.rope_sine[n:n + width]) if m.cfg.variant == "modern" else None
        mask = None
        if width > 1 and n:
            mask = torch.ones(width, n + width, dtype=torch.bool, device=new.device).tril(diagonal=n)
        x = m.walk(x, lambda layer, block, q, k, v: self._attend(layer, block, q, k, v, factors, n, mask))
        self.ids = list(ids)
        return m.head(x[:, -1])[0]

    def _attend(self, layer, block, q, k, v, factors, past, mask):
        width = q.shape[2]
        if block.modern:
            q, k = pilot.rotary(q, factors), pilot.rotary(k, factors)
        self.k[layer, :, :, past:past + width] = k
        self.v[layer, :, :, past:past + width] = v
        keys = block.expand_kv(self.k[layer, :, :, :past + width])
        values = block.expand_kv(self.v[layer, :, :, :past + width])
        if width == 1:
            return torch.nn.functional.scaled_dot_product_attention(q, keys, values)
        if mask is None:
            return torch.nn.functional.scaled_dot_product_attention(q, keys, values, is_causal=True)
        return torch.nn.functional.scaled_dot_product_attention(q, keys, values, attn_mask=mask)


def is_speaker(token: str) -> bool:
    return len(token) == 4 and token.startswith("<s") and token.endswith(">") and token[2].isdigit()


def previous_speakers(tokens: list[str], opener: int) -> set[str]:
    """Speakers with an actual earlier message, excluding the current one."""
    return {t for i, t in enumerate(tokens[:opener])
            if is_speaker(t) and (i == 0 or tokens[i - 1] != "<re>") and t != tokens[opener]}


def fit(tokens: list[str], limit: int) -> list[str]:
    """Keep the header and as many whole recent messages as fit, like a training window."""
    if len(tokens) <= limit:
        return tokens
    starts = [i for i, t in enumerate(tokens) if is_speaker(t) and tokens[i - 1] != "<re>"]
    if not starts:
        return tokens[-limit:]
    header = tokens[:starts[0]]
    for start in starts:
        if len(header) + len(tokens) - start <= limit:
            return header + tokens[start:]
    return header + tokens[-(limit - len(header)):]


def is_bot_command(text: str) -> bool:
    """True for a message addressed to the bot, e.g. "tomcat show me boots"."""
    return " ".join(text.lower().split()).lstrip("@!/ ").startswith(("tomcat", "tom cat"))


# The bot must never ping anyone: no user or role mentions (the corpus writes
# both as "@user"), no @everyone / @here. Every token that can produce an "@"
# is banned outright, and a finished message is checked again as a backstop.
# Whatever posts to Discord must still send with allowed_mentions set to none.
NEVER = ("<pad>", "<bos>", "<xemoji>", "<cats>", "<reply_target>", "<quote>", "<quote_end>", "@user", "@", "<0x40>",
         # grade tags of lm_grade_cond.py (header-only control tokens; never written)
         "<0x01>", "<0x02>", "<0x03>", "<0x04>", "<0x05>")


def banned_ids(tokenizer) -> list[int]:
    ids = [tokenizer.id[t] for t in NEVER if t in tokenizer.id]
    ids += [i for i, t in enumerate(tokenizer.vocab) if "@" in t or "＠" in t]
    return sorted(set(ids))


def chat_banned_ids(tokenizer) -> list[int]:
    """banned_ids plus the generic <img> marker, for replies a person reads (chat, A/B cards).

    Members often attach a picture to a message, so models learn to end a reply with <img>,
    but the bot has no picture to send; it only showed up as "[image]". Cat-photo labels
    (<photo> ...) stay allowed. Evals that measure attachment rates use banned_ids instead.
    """
    return sorted(set(banned_ids(tokenizer)) | {tokenizer.id[t] for t in ("<img>",) if t in tokenizer.id})


# Names the bot must never write (a founder's name that appears in member messages).
# Any word starting with one counts, in any case ("Eryn", "eryns"); "everynyan" does not.
BLOCKED_NAMES = re.compile(r"(?<![^\W_])eryn", re.IGNORECASE)
# Private lists kept out of git (cache/ is ignored): members' full names and slur stems.
BLOCKLIST_DIR = Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm" / "blocklist"


def word_pattern(stems):
    """One case-insensitive regex matching any stem as a whole word; spaces in a stem match any spacing."""
    body = "|".join(s for s in stems)
    return re.compile(r"(?<![^\W_])(?:" + body + r")(?![^\W_])", re.IGNORECASE) if stems else None


def load_blocklist(folder: Path = BLOCKLIST_DIR):
    """(names, slurs) regexes from the private blocklist folder; None for a list that is missing."""
    def read(name):
        path = folder / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    names = sorted(read("member_full_names.json"), key=len, reverse=True)
    names = [re.escape(n).replace(r"\ ", r"[\s_.]+") for n in names]
    return word_pattern(names), word_pattern(read("slur_patterns.json"))


BLOCKED_FULL_NAMES, BLOCKED_SLURS = load_blocklist()


def is_unsendable(text: str) -> bool:
    """A message the bot must not post: a command to itself, anything that could ping, a blocked name or a slur."""
    return (is_bot_command(text) or bool(re.search(r"@|＠|<@|<#", text)) or bool(BLOCKED_NAMES.search(text))
            or any(p is not None and p.search(text) for p in (BLOCKED_FULL_NAMES, BLOCKED_SLURS)))


@torch.inference_mode()
def generate(model, tokenizer, prefix, device, messages, max_tokens, temperature, top_p, banned, generator,
             use_cache=True):
    tokens, new = list(prefix), []
    speakers = [i for i, t in enumerate(tokenizer.vocab) if is_speaker(t)]
    done = retries = 0
    # Exact type check: a research subclass with its own forward() (e.g. untied output) is
    # handled by KVCache only if it is UntiedCausalLM, whose body is the pilot's.
    cache = None
    if use_cache and type(model) in (pilot.CausalLM, lm_train.UntiedCausalLM):
        # One cache per model, kept across calls: its CUDA graph is captured once, and a
        # new prompt that shares a prefix with the last one reuses that work too.
        cache = getattr(model, "_kv_cache", None)
        if cache is None:
            cache = model._kv_cache = KVCache(model)
    while len(new) < max_tokens:
        window = fit(tokens, model.cfg.max_length)
        window_ids = [tokenizer.id[t] for t in window]
        if cache is not None:
            logits = cache.logits(window_ids).float().cpu()
        else:
            ids = torch.tensor([window_ids], dtype=torch.long, device=device)
            logits = model(ids)[0, -1].float().cpu()
        logits[banned] = -torch.inf
        # Keep the conversation layout valid: a message opens with a speaker
        # slot, a reply marker is followed by one, and neither a new speaker
        # nor the end of the conversation can appear in the middle of a message.
        last = tokens[-1]
        if last == "<re>" or last == "<eom>" or not any(is_speaker(t) for t in tokens):
            allowed = torch.full_like(logits, -torch.inf)
            allowed[speakers] = logits[speakers]
            if last == "<re>":
                # A reply can target only another speaker who has an actual
                # earlier message in the supplied/generated conversation.
                opener = next((i for i in range(len(tokens) - 2, -1, -1)
                               if is_speaker(tokens[i]) and (i == 0 or tokens[i - 1] != "<re>")), None)
                choices = previous_speakers(tokens, opener) if opener is not None else set()
                for speaker in speakers:
                    if tokenizer.vocab[speaker] not in choices:
                        allowed[speaker] = -torch.inf
            logits = allowed
        else:
            logits[speakers] = -torch.inf
            logits[tokenizer.id["<eos>"]] = -torch.inf
            # A reply marker is valid only immediately after the message's
            # opening speaker, not after text or a reply target.
            if not is_speaker(last) or (len(tokens) > 1 and tokens[-2] == "<re>"):
                logits[tokenizer.id["<re>"]] = -torch.inf
            elif not previous_speakers(tokens, len(tokens) - 1):
                logits[tokenizer.id["<re>"]] = -torch.inf
        if not torch.isfinite(logits).any():
            break  # malformed prefix or no valid speaker choice
        probs = torch.softmax(logits / temperature, dim=0)
        # The nucleus almost always sits inside the top 256 tokens; sorting only those
        # gives the same kept set. Fall back to a full sort when it does not.
        ordered, order = probs.topk(min(256, probs.numel()))
        if float(ordered.sum()) < top_p:
            ordered, order = probs.sort(descending=True)
        keep = ordered.cumsum(0) - ordered < top_p  # smallest set reaching top_p
        ordered = ordered * keep
        token = tokenizer.vocab[order[torch.multinomial(ordered / ordered.sum(), 1, generator=generator)].item()]
        if token == "<eos>":
            break
        tokens.append(token)
        new.append(token)
        if token == "<eom>":
            # Members often address the bot ("tomcat show me boots"); the bot
            # should never say that itself, so such a message is resampled.
            opener = max(j for j, t in enumerate(tokens) if is_speaker(t) and tokens[j - 1] != "<re>")
            body = [t for k, t in enumerate(tokens[opener + 1:-1], opener + 1)
                    if t != "<re>" and not (is_speaker(t) and tokens[k - 1] == "<re>")]
            if is_unsendable(tokenizer.decode(body)):
                retries += 1
                tokens = tokens[:max(opener, len(prefix))]
                new = tokens[len(prefix):]
                if retries >= 20:
                    break  # never return the unsafe message after retries
                continue
            done += 1
            if done >= messages:
                break
    # A token limit can leave an unfinished message. Do not return an unsafe
    # partial message just because it did not reach the end-of-message check.
    if new and new[-1] != "<eom>":
        opener = max((j for j, t in enumerate(tokens) if is_speaker(t)
                      and (j == 0 or tokens[j - 1] != "<re>")), default=None)
        if opener is not None:
            body = [t for k, t in enumerate(tokens[opener + 1:], opener + 1)
                    if t != "<re>" and not (is_speaker(t) and tokens[k - 1] == "<re>")]
            if is_unsendable(tokenizer.decode(body)):
                new = tokens[len(prefix):max(opener, len(prefix))]
    return new


class PromptRows:
    """n sampling rows that share one prompt: the prompt runs once, its keys/values are copied to every row, then
    each step() adds one token per row. .logits holds the latest next-token logits [n, vocab]."""

    def __init__(self, model, ids: list[int], n: int):
        cfg, block0 = model.cfg, model.blocks[0]
        p = next(model.parameters())
        self.model, self.device, self.heads, self.width = model, p.device, block0.heads, cfg.width
        self.head = self.width // self.heads
        self.loops = model.loop_count()  # looped models: one cache slot per (loop, layer)
        self.k = torch.zeros((self.loops * len(model.blocks), n, block0.kv_heads, cfg.max_length, self.head), dtype=p.dtype,
                             device=self.device)
        self.v = torch.zeros_like(self.k)
        self.out_weight = model.output.weight if hasattr(model, "output") else model.token.weight
        self.logits = self._run(torch.tensor([ids], device=self.device), 0).expand(n, -1)
        self.k[:, 1:] = self.k[:, :1]  # every row shares the prompt
        self.v[:, 1:] = self.v[:, :1]
        self.position = len(ids)

    def step(self, token):
        """token [n] appended at the next position; returns (and keeps) the new logits."""
        self.logits = self._run(token[:, None], self.position)
        self.position += 1
        return self.logits

    def _run(self, ids, start):
        """ids [rows, steps] at positions start.. ; writes the cache, returns last-position logits."""
        model, cfg, heads, head, width = self.model, self.model.cfg, self.heads, self.head, self.width
        rows, steps = ids.shape
        x = model.embed(ids)
        if model.position is not None:
            x = x + model.position(torch.arange(start, start + steps, device=self.device))[None]
        factors = ((model.rope_cosine[start:start + steps], model.rope_sine[start:start + steps])
                   if cfg.variant == "modern" else None)
        def attend(layer, block, q, k, v):
            if block.modern:
                q, k = pilot.rotary(q, factors), pilot.rotary(k, factors)
            self.k[layer, :rows, :, start:start + steps] = k
            self.v[layer, :rows, :, start:start + steps] = v
            keys = block.expand_kv(self.k[layer, :rows, :, :start + steps])
            values = block.expand_kv(self.v[layer, :rows, :, :start + steps])
            return torch.nn.functional.scaled_dot_product_attention(q, keys, values,
                                                                    is_causal=steps > 1 and start == 0)

        x = model.walk(x, attend)
        return model.head(x[:, -1])


@torch.inference_mode()
def generate_replies(model, tokenizer, prefix, n, max_tokens, temperature, top_p, banned, generator):
    """n independent one-message replies to the same prompt, sampled together as one batch.

    `prefix` ends where the reply's text starts (e.g. "... <s3> <re> <s1>"). The prompt is run
    once; its keys/values are shared by all n rows, then every row adds one token per step, so
    n replies cost about as much as one. Per row the rules match `generate` inside a message:
    no speaker slot, no reply marker, no end of conversation, no banned token; a row ends at
    <eom>. Replies that are unsendable or hit max_tokens are dropped (returned as None), so
    the caller sees how many of the n survived. `generator` must live on the model's device.
    Returns n token lists (ending in <eom>) or None.
    """
    window = fit(list(prefix), model.cfg.max_length - max_tokens)
    rows_state = PromptRows(model, [tokenizer.id[t] for t in window], n)
    logits, device = rows_state.logits, rows_state.device
    blocked = torch.zeros(logits.shape[1], dtype=torch.bool, device=device)
    blocked[[i for i, t in enumerate(tokenizer.vocab) if is_speaker(t)]] = True
    blocked[[tokenizer.id["<eos>"], tokenizer.id["<re>"]] + list(banned)] = True
    eom = tokenizer.id["<eom>"]
    rows = [[] for _ in range(n)]
    done = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(max_tokens):
        logits = logits.float().masked_fill(blocked, -torch.inf)
        probs = torch.softmax(logits / temperature, dim=-1)
        ordered, order = probs.sort(dim=-1, descending=True)
        ordered = ordered * ((ordered.cumsum(-1) - ordered) < top_p)  # smallest set reaching top_p
        token = order.gather(1, torch.multinomial(ordered, 1, generator=generator))[:, 0]
        token = torch.where(done, torch.full_like(token, eom), token)
        for r, t in enumerate(token.tolist()):
            if not rows[r] or rows[r][-1] != eom:
                rows[r].append(t)
        done |= token == eom
        if bool(done.all()):
            break
        logits = rows_state.step(token)
    replies = []
    for row in rows:
        tokens = [tokenizer.vocab[t] for t in row]
        if not tokens or tokens[-1] != "<eom>" or is_unsendable(tokenizer.decode(tokens[:-1])):
            replies.append(None)
        else:
            replies.append(tokens)
    return replies


def message_starts(tokens: list[str]) -> list[int]:
    """Indices where a message opens: a speaker slot that is not a reply target."""
    return [i for i, t in enumerate(tokens) if is_speaker(t) and (i == 0 or tokens[i - 1] != "<re>")]


def context_views(prefix: list[str], keep=(None, 6, 3), tags: bool = True) -> list[list[str]]:
    """Copies of a reply prompt that see the chat differently, for averaging the model's predictions over them
    (reply-time augmentation / prompt ensembling). Each entry of keep is how many earlier messages the view keeps
    (None = all), cut at message boundaries like a training window, so every view looks like something the model
    trained on. tags=True adds one more view without the channel and cat tags (training dropped them at times).
    Views that come out the same are kept once."""
    starts = message_starts(prefix)
    if not starts:
        return [list(prefix)]
    header, reply_open, earlier = prefix[:starts[0]], starts[-1], starts[:-1]
    views = []
    for k in keep:
        first = earlier[-k] if k and len(earlier) > k else (earlier[0] if earlier else reply_open)
        views.append(header + prefix[first:])
    if tags and header[:1] == ["<bos>"]:
        views.append(header[:2] + prefix[starts[0]:])  # <bos> <yYYYY>: no channel or cat tags
    unique = []
    for v in views:
        if v not in unique:
            unique.append(v)
    return unique


def bare_prefix(prefix: list[str]) -> list[str]:
    """The prompt with the chat removed: header plus the reply's speaker slot. A reply marker is dropped too (there
    is no earlier message to reply to), so the bare prompt also ends where the reply's text starts."""
    starts = message_starts(prefix)
    return prefix[:starts[0]] + [prefix[starts[-1]]] if starts else list(prefix)


@torch.inference_mode()
def generate_replies_steered(model, tokenizer, prefix, n, max_tokens, temperature, top_p, banned, generator,
                             views=None, contrast=0.0, plausible=0.1, min_tokens=0):
    """generate_replies that spends extra passes per token to follow the chat more closely.

    views: list of prompts (see context_views); each step the model's next-token probabilities are averaged over
    them (one pass per view). None = just prefix.
    contrast: context-aware decoding. Scores become (1 + contrast) * log p(with chat) - contrast * log p(bare
    prompt), which favors words the chat makes more likely over words that fit any chat (one more pass). Only
    tokens with p(with chat) >= plausible * the top token's are allowed, so the contrast can't pick a word the
    model thinks is wrong. contrast 0 and one view = generate_replies.
    min_tokens: no <eom> before a row has that many tokens (pushes for longer replies).
    Same rules and return value as generate_replies.
    """
    views = [list(prefix)] if not views else views
    prompts = [fit(list(v), model.cfg.max_length - max_tokens) for v in views]
    if contrast:
        prompts.append(bare_prefix(prefix))
    states = [PromptRows(model, [tokenizer.id[t] for t in v], n) for v in prompts]
    device = states[0].device
    vocab = states[0].logits.shape[1]
    blocked = torch.zeros(vocab, dtype=torch.bool, device=device)
    blocked[[i for i, t in enumerate(tokenizer.vocab) if is_speaker(t)]] = True
    blocked[[tokenizer.id["<eos>"], tokenizer.id["<re>"]] + list(banned)] = True
    eom = tokenizer.id["<eom>"]
    rows = [[] for _ in range(n)]
    done = torch.zeros(n, dtype=torch.bool, device=device)
    n_views = len(views)
    for step in range(max_tokens):
        if step == min_tokens:
            blocked[eom] = False
        elif step == 0 and min_tokens:
            blocked[eom] = True
        logps = [torch.log_softmax(st.logits.float().masked_fill(blocked, -torch.inf), dim=-1) for st in states]
        mixed = torch.logsumexp(torch.stack(logps[:n_views]), dim=0) - math.log(n_views)  # mean of probabilities
        if contrast:
            ok = mixed >= mixed.max(dim=-1, keepdim=True).values + math.log(plausible)
            score = (1 + contrast) * mixed - contrast * logps[-1].clamp_min(-1e4)
            score = score.masked_fill(~ok, -torch.inf)
        else:
            score = mixed
        probs = torch.softmax(score / temperature, dim=-1)
        ordered, order = probs.sort(dim=-1, descending=True)
        ordered = ordered * ((ordered.cumsum(-1) - ordered) < top_p)
        token = order.gather(1, torch.multinomial(ordered, 1, generator=generator))[:, 0]
        token = torch.where(done, torch.full_like(token, eom), token)
        for r, t in enumerate(token.tolist()):
            if not rows[r] or rows[r][-1] != eom:
                rows[r].append(t)
        done |= token == eom
        if bool(done.all()):
            break
        for st in states:
            st.step(token)
    replies = []
    for row in rows:
        tokens = [tokenizer.vocab[t] for t in row]
        if not tokens or tokens[-1] != "<eom>" or is_unsendable(tokenizer.decode(tokens[:-1])):
            replies.append(None)
        else:
            replies.append(tokens)
    return replies


def render(tokenizer, tokens: list[str]) -> list[str]:
    """Turn generated tokens into one readable line per message."""
    lines, current = [], None
    i = 0

    def close():
        if current is None:
            return
        text = tokenizer.decode(current["text"])
        extra = ""
        if current["photo"] is not None:
            extra = "  [photo of " + (tokenizer.decode(current["photo"]).strip() or "?") + "]"
        elif current["img"]:
            extra = "  [image]"
        reply = f" (to {current['re']})" if current["re"] else ""
        if current["quote"] is not None:
            reply += f" [quoting: {tokenizer.decode(current['quote']).strip() or '?'}]"
        lines.append(f"{current['who']}{reply}: {text}{extra}")

    while i < len(tokens):
        t = tokens[i]
        if is_speaker(t) and current is None:
            current = {"who": t[1:-1], "re": "", "text": [], "photo": None, "img": False,
                       "quote": None, "in_quote": False}
        elif current is None:
            current = {"who": "??", "re": "", "text": [t], "photo": None, "img": False,
                       "quote": None, "in_quote": False}
        elif current["in_quote"]:
            if t == "<quote_end>":
                current["in_quote"] = False
            else:
                current["quote"].append(t)
        elif t == "<quote>":
            current["quote"], current["in_quote"] = [], True
        elif t == "<re>" and i + 1 < len(tokens) and is_speaker(tokens[i + 1]):
            current["re"] = tokens[i + 1][1:-1]
            i += 1
        elif t == "<eom>":
            close()
            current = None
        elif t == "<photo>":
            current["photo"] = []
        elif t == "<img>":
            current["img"] = True
        elif current["photo"] is not None:
            current["photo"].append(t)
        else:
            current["text"].append(t)
        i += 1
    if current is not None:
        close()
        lines[-1] += "  [cut off]"
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--channel", default="general")
    ap.add_argument("--year", type=int, default=2026)
    ap.add_argument("--cats", default="", help="comma-separated cats the conversation has been about")
    ap.add_argument("--no-tags", action="store_true", help="leave out the channel and cats tags")
    ap.add_argument("--prompt", action="append", default=[], help='earlier message; "2: text" sets the speaker slot')
    ap.add_argument("--as-speaker", type=int, default=0, help="force the reply's speaker slot (1-8)")
    ap.add_argument("--names", default="",
                    help='name-pointer tokenizers only: "1=Name,2=Name" gives each speaker slot a display name. The '
                         "prompt's names become <name_k> / <name_other>, and replies show <name_k> as the plain "
                         "name (no @ ping)")
    ap.add_argument("--messages", type=int, default=1, help="messages to generate per sample")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        ap.error("temperature must be positive and top-p in (0, 1]")

    tokenizer = Tokenizer.load(args.tokenizer)
    device = torch.device(args.device)
    model, step = load_model(args.model, tokenizer, device)

    msgs = []
    for prompt in args.prompt:
        head, sep, rest = prompt.partition(":")
        if sep and head.strip().isdigit() and 1 <= int(head) <= 8:
            msgs.append({"s": int(head), "text": rest.strip()})
        else:
            msgs.append({"s": 1, "text": prompt.strip()})
    slot_names = {}
    for part in filter(None, (p.strip() for p in args.names.split(","))):
        slot, sep, name = part.partition("=")
        if not (sep and slot.strip().isdigit() and 1 <= int(slot) <= 8 and name.strip()):
            ap.error('--names takes "1=Name,2=Name" with slots 1-8')
        slot_names[int(slot)] = name.strip()
    show = lambda line: line  # noqa: E731
    if slot_names:
        if not getattr(tokenizer, "names", False):
            ap.error("--names needs a tokenizer with name-pointer tokens")
        import lm_name_pointers
        pointers, holders = lm_name_pointers.reply_pointers(slot_names, cats={c.lower() for c in tokenizer.protected})
        for m in msgs:
            m["text"] = pointers.rewrite(m["text"], holders)
        show = lambda line: lm_name_pointers.fill(line, slot_names)  # noqa: E731
    cats = [c.strip().lower() for c in args.cats.split(",") if c.strip()]
    unknown = [c for c in cats if c not in tokenizer.protected]
    if unknown:
        print(f"note: not a known cat name, spelled out in pieces: {', '.join(unknown)}")
    session = {"year": args.year, "channel": args.channel, "msgs": msgs}
    prefix = tokenizer.session_tokens(session, tags=not args.no_tags, known_cats=cats or None)[:-1]
    missing = [t for t in prefix if t not in tokenizer.id]
    if missing:
        raise SystemExit(f"prompt uses tokens the tokenizer does not have: {missing[:5]}")
    if not args.no_tags and f"<#{args.channel}>" not in tokenizer.id:
        print(f"note: channel '{args.channel}' is not in the vocabulary; using the catch-all channel tag")
    if getattr(model, "reply_format", None) and msgs:
        from lm_exact_replies import chat_prefix
        speaker = args.as_speaker or next((i for i in range(1, 9)
                                           if i not in {m["s"] for m in msgs}), 2)
        prefix = chat_prefix(tokenizer, session, speaker, model.cfg.max_length,
                             model.reply_format["response_reserve"])
        args.as_speaker = speaker
        args.max_tokens = min(args.max_tokens, model.reply_format["response_reserve"])
    elif args.as_speaker:
        prefix.append(f"<s{args.as_speaker}>")

    banned = banned_ids(tokenizer)
    generator = torch.Generator().manual_seed(args.seed)
    print(f"model step {step}; year {args.year}; channel {args.channel}; cats {cats or 'none'}; "
          f"temperature {args.temperature}; top-p {args.top_p}")
    for line in render(tokenizer, prefix[prefix.index(next((t for t in prefix if is_speaker(t)), prefix[-1])):]
                       if msgs else []):
        print("  > " + line.replace("  [cut off]", ""))
    for n in range(args.samples):
        new = generate(model, tokenizer, prefix, device, args.messages, args.max_tokens,
                       args.temperature, args.top_p, banned, generator)
        shown = ([f"<s{args.as_speaker}>"] if args.as_speaker else []) + new
        for k, line in enumerate(render(tokenizer, shown)):
            line = show(line)
            print(f"{n + 1:>3}. {line}" if k == 0 else f"     {line}")


if __name__ == "__main__":
    main()
