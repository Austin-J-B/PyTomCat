"""Local evidence checking for TomCat replies. Unclear evidence produces no grade."""
from __future__ import annotations

import re
import sys

import torch

import lm_judge as j

TEACHER = j.PRIVATE.parent / "feeding_language"
REACTION = re.compile(r"(?:yes+|yea+h*|yep|yup|no+|nah+|lol+|lmao|omg|same|ok(?:ay)?|"
                      r"i (?:do not|don't|dont) know|idk|thanks|thank you|nice|true|fair|yeah that's fair)", re.I)
YES_NO = re.compile(r"(yes|yeah|yep|yup|no|nah)(?:[!?\.]+)?", re.I)
COPULA = r"is|are|was|were"
PLACE = r"at|by|in|near|on|outside|inside|under|behind|next to|across from"
TIME = r"\d|one\b|two\b|three\b|four\b|five\b|six\b|seven\b|eight\b|nine\b|ten\b|eleven\b|twelve\b"


def clean(text):
    return j.one_line(text).strip().replace("’", "'")


def question_claim(question, reply):
    """Resolve a short answer only for question and answer forms with a clear reading."""
    q = clean(question).rstrip("?! .")
    a = clean(reply).rstrip("!. ")
    if not q or not a or a.endswith("?") or len(a.split()) > 8:
        return None
    q = re.sub(r"(?i)^(where|when)'s\b", r"\1 is", q)
    if m := re.fullmatch(rf"where ({COPULA}) (.+?)", q, re.I):
        if re.match(rf"^(?:{PLACE})\b", a, re.I):
            verb, subject = m.groups()
            return f"{subject} {verb} {a}"
    if m := re.fullmatch(rf"(?:what time|when) ({COPULA}) (.+?)(?: then| again)?", q, re.I):
        if re.match(rf"(?:at\b|on\b|around\b|{TIME})", a, re.I):
            verb, subject = m.groups()
            prep = "at " if re.match(TIME, a, re.I) else ""
            return f"{subject} {verb} {prep}{a}"
    if m := re.fullmatch(r"which one is (.+?)(?: again)?", q, re.I):
        if name := re.fullmatch(r"(?:that's|it's|that is|it is) ([\w'-]+(?: [\w'-]+)?)", a, re.I):
            return f"{name[1]} is the {m[1]} one"
    if m := re.fullmatch(r"who ([a-z]+ .+)", q, re.I):
        name = re.fullmatch(r"(?:(?:that's|it's|that was|it was) )?([\w'-]+)(?: (?:has it|did))?", a, re.I)
        if name and not REACTION.fullmatch(name[1]) and name[1].lower() not in {"i", "you", "he", "she", "they"}:
            return f"{name[1]} {m[1]}"
    if m := re.fullmatch(r"what (still .+|needs? .+)", q, re.I):
        if subject := re.fullmatch(r"(?:just )?(the [a-z]+(?: [a-z]+)?)", a, re.I):
            return f"{subject[1]} {m[1]}"
    if m := re.fullmatch(r"(is|are|was|were) (the [\w'-]+(?: [\w'-]+)?) (.+)", q, re.I):
        if answer := YES_NO.fullmatch(a):
            negation = " not" if answer[1].lower() in {"no", "nah"} else ""
            return f"{m[2]} {m[1].lower()}{negation} {m[3]}"
    return None


def opposite(claim):
    """Return an explicit opposite for simple claims only, for a second evidence check."""
    if re.search(r"[,;?:]|[.!]\s|\b(?:and|or|but|maybe|might|should|could)\b", claim, re.I):
        return None
    if m := re.fullmatch(rf"(.+?) ({COPULA}) (.+)", claim.strip(".! "), re.I):
        subject, verb, remainder = m.groups()
        if len(subject.split()) > 6 or len(remainder.split()) > 10:
            return None
        if remainder.lower().startswith("not "):
            return f"{subject} {verb} {remainder[4:]}"
        return f"{subject} {verb} not {remainder}"
    return None


def evidence_input(item, reply):
    messages = [(m["s"], clean(m["text"])) for m in item["context"] if m.get("text")]
    if not messages:
        return "", None, None, False
    parent = item.get("parent", len(item["context"]) - 1)
    question = item["context"][parent]["text"] if 0 <= parent < len(item["context"]) else messages[-1][1]
    text = clean(reply).strip()
    claim = question_claim(question, text)
    if not claim and (not text or text.endswith("?") or REACTION.fullmatch(text.rstrip(".!? "))):
        return "", None, None, False
    # A standalone question gives no independent evidence of the answer.
    if len(messages) == 1 and (question.rstrip().endswith("?") or claim):
        return "", None, None, True
    premise = "\n".join(f"Member {speaker}: {message}" for speaker, message in messages[-8:])
    normalized = claim or text
    return premise, normalized, opposite(normalized), True


class GroundingChecker:
    def __init__(self, device):
        sys.path[:0] = [str(TEACHER / "vendor_nli"), str(TEACHER / "vendor")]
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        path = TEACHER / "teacher_modernbert"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            reference_compile=False, attn_implementation="sdpa").to(device).eval()
        self.label = self.model.config.label2id["entailment"]

    @torch.inference_mode()
    def entailment(self, samples):
        # Reuse repeated premises/hypotheses, then pad within similarly sized batches.
        unique = list(dict.fromkeys(samples))
        unique.sort(key=lambda pair: len(pair[0]) + len(pair[1]))
        scores = {}
        for start in range(0, len(unique), 16):
            batch = unique[start:start + 16]
            tokens = self.tokenizer([p for p, _ in batch], [q for _, q in batch], padding=True,
                                    truncation=True, max_length=320, return_tensors="pt").to(self.device)
            result = self.model(**tokens).logits.float().softmax(-1)[:, self.label].tolist()
            scores.update(zip(batch, result, strict=True))
        return [scores[pair] for pair in samples]

    def score(self, candidates):
        prepared = [evidence_input(item, text) for item, text in candidates]
        requests = []
        for (premise, claim, negation, _), (_, text) in zip(prepared, candidates, strict=True):
            if claim:
                requests.append((premise, claim))
                if claim != clean(text):
                    requests.append((premise, clean(text)))
                if negation:
                    requests.append((premise, negation))
        scores = iter(self.entailment(requests))
        grades = []
        for (premise, claim, negation, checkable), (_, text) in zip(prepared, candidates, strict=True):
            support = counter = None
            label = "unknown" if checkable else "not_applicable"
            if claim:
                support = next(scores)
                if claim != clean(text):
                    # Preserve raw support for diagnostics, but use the resolved claim for decisions.
                    raw_support = next(scores)
                else:
                    raw_support = support
                counter = next(scores) if negation else None
                if support >= .90 and (counter is None or counter <= .10):
                    label = "supported"
                elif counter is not None and counter >= .95 and support <= .05:
                    label = "contradicted"
            else:
                raw_support = None
            grades.append({"grade": {"supported": 3, "contradicted": 0}.get(label), "status": label,
                           "support": support, "raw_support": raw_support, "counter_support": counter})
        return grades
