"""Everyday category knowledge and basic cat facts of a TomCat LM checkpoint (local research, 2026-11-23).

AJ: it doesn't need its favorite soda right, but it should know pepsi is a soda and peanut butter is a food. A
cloze-style knowledge probe (Petroni et al. 2019, "Language Models as Knowledge Bases?"): the model scores short
statements written as one chat message, and an item passes when the true one is the most likely.

1. Categories: "{word} is a kind of {category}" for every category; the pick is the category with the highest
   log p, CALIBRATED by subtracting log p of the same category after a content-free subject ("that is a kind of
   {category}"), so a category word the model likes in general doesn't win everywhere (Zhao et al. 2021, "Calibrate
   Before Use"). Two templates ("kind of" / "type of"), scores summed. Chance = 1 / number of categories.
2. Cat facts: minimal pairs (true vs false statement differing in a word or two); pass when the true one has the
   higher total log p. Chance = 50%.

All items are written here (no member text). Scored under two chat headers: "english" (public channel -> the
tokenizer's <#other>, 2025: what the stage 0 English text trained under) and "server" (cats-on-campus 2026, what
the dashboard chat uses). Stage 0 never saw the server header, so only its "english" numbers mean anything.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lm_category_test.py --checkpoint NAME=PATH ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "cache" / "tomcat_lm"
CORPUS = PRIVATE / "corpus_v2"
OUT = PRIVATE / "analysis" / "understanding"

CATEGORIES = {
    "drink": ["pepsi", "coke", "sprite", "dr pepper", "root beer", "mountain dew", "lemonade", "coffee", "tea", "milk",
              "orange juice", "water"],
    "food": ["peanut butter", "pizza", "pasta", "a sandwich", "rice", "bread", "a burger", "cereal", "soup", "tacos",
             "cheese", "chicken nuggets"],
    "animal": ["a dog", "a cat", "a horse", "a cow", "a squirrel", "a raccoon", "a bird", "a fish", "a rabbit",
               "a deer", "a frog", "a possum"],
    "color": ["red", "blue", "green", "yellow", "purple", "orange", "pink", "black", "white", "brown", "gray",
              "teal"],
    "sport": ["soccer", "basketball", "football", "baseball", "tennis", "volleyball", "golf", "hockey", "swimming",
              "softball", "lacrosse", "track"],
    "vehicle": ["a car", "a truck", "a bus", "a bike", "a motorcycle", "a train", "a plane", "a scooter", "a van",
                "a boat", "a taxi", "a tractor"],
    "subject": ["biology", "chemistry", "math", "history", "psychology", "physics", "english", "economics",
                "nursing", "engineering", "art", "spanish"],
    "piece of clothing": ["a shirt", "a jacket", "a hoodie", "jeans", "a hat", "socks", "shoes", "a dress",
                          "shorts", "a sweater", "a scarf", "gloves"],
}
TEMPLATES = ("{x} is a kind of {c}", "{x} is a type of {c}")
NEUTRAL = "that"
CAT_FACTS = [
    ("a tabby cat has stripes", "a tabby cat has feathers"),
    ("cats have four legs", "cats have six legs"),
    ("cats have whiskers", "cats have gills"),
    ("cats have fur", "cats have scales"),
    ("cats have tails", "cats have antlers"),
    ("a kitten is a baby cat", "a kitten is a baby dog"),
    ("cats say meow", "cats say moo"),
    ("cats purr when they are happy", "cats bark when they are happy"),
    ("a calico cat is orange, black and white", "a calico cat is neon green"),
    ("a tuxedo cat is black and white", "a tuxedo cat is purple and yellow"),
    ("an orange cat has orange fur", "an orange cat has blue fur"),
    ("a black cat has black fur", "a black cat has green fur"),
    ("kittens drink milk", "kittens drink gasoline"),
    ("cats eat cat food", "cats eat rocks"),
    ("cats like to sleep in the sun", "cats like to sleep in the ocean"),
    ("cats can climb trees", "cats can fly over trees"),
    ("cats have sharp claws", "cats have soft hooves"),
    ("a cat is smaller than a horse", "a cat is bigger than a horse"),
    ("cats hunt mice", "cats hunt sharks"),
    ("feral cats live outside", "feral cats live underwater"),
]


def header(english):
    return ["<bos>", "<y2025>", "<#public>"] if english else ["<bos>", "<y2026>", "<#cats-on-campus>"]


@torch.inference_mode()
def logp(model, tokenizer, head, texts, device):
    """Total log p of each text as one message (<s1> text <eom>) after the header."""
    pad = tokenizer.id["<pad>"]
    rows = []
    for t in texts:
        body = tokenizer.session_tokens({"year": 2026, "channel": "x", "cats": [], "msgs": [{"s": 1, "text": t}]},
                                        tags=False)[2:-1]
        rows.append([tokenizer.id[x if x in tokenizer.id else "<#other>"] for x in head] +
                    [tokenizer.id[x] for x in body])
    out = []
    for b in range(0, len(rows), 64):
        group = rows[b:b + 64]
        width = max(map(len, group))
        ids = torch.full((len(group), width), pad, dtype=torch.long)
        for r, row in enumerate(group):
            ids[r, :len(row)] = torch.tensor(row)
        ids = ids.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            lp = model(ids[:, :-1]).float().log_softmax(-1).gather(-1, ids[:, 1:, None])[..., 0]
        for r, row in enumerate(group):
            out.append(lp[r, len(head) - 1:len(row) - 1].sum().item())  # from <s1> on
    return out


def run(model, tokenizer, device, english):
    head = header(english)
    cats = list(CATEGORIES)
    neutral = {}
    for tpl in TEMPLATES:
        for c, s in zip(cats, logp(model, tokenizer, head, [tpl.format(x=NEUTRAL, c=c) for c in cats], device)):
            neutral[tpl, c] = s
    per_cat, wrong = {c: [] for c in cats}, {}
    for true_c, words in CATEGORIES.items():
        for w in words:
            score = dict.fromkeys(cats, 0.0)
            for tpl in TEMPLATES:
                for c, s in zip(cats, logp(model, tokenizer, head, [tpl.format(x=w, c=c) for c in cats], device)):
                    score[c] += s - neutral[tpl, c]
            pick = max(score, key=score.get)
            per_cat[true_c].append(pick == true_c)
            if pick != true_c:
                wrong[w] = pick
    facts = []
    for t, f in CAT_FACTS:
        a, b = logp(model, tokenizer, head, [t, f], device)
        facts.append(a > b)
    n = sum(map(len, per_cat.values()))
    return {"categories": {"accuracy": round(sum(sum(v) for v in per_cat.values()) / n, 4), "items": n,
                           "chance": round(1 / len(cats), 4),
                           "by_category": {c: round(sum(v) / len(v), 3) for c, v in per_cat.items()},
                           "wrong": wrong},
            "cat_facts": {"accuracy": round(sum(facts) / len(facts), 4), "pairs": len(facts), "chance": 0.5,
                          "failed": [t for (t, _), ok in zip(CAT_FACTS, facts) if not ok]}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", nargs="+", required=True, help="NAME=PATH")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    tokenizer = Tokenizer.load(CORPUS / "tokenizer_6000.json")
    OUT.mkdir(parents=True, exist_ok=True)
    for spec in args.checkpoint:
        name, path = spec.split("=", 1)
        model, _ = lm_sample.load_model(Path(path), tokenizer, device)
        result = {"name": name, "checkpoint": path,
                  "english": run(model, tokenizer, device, True), "server": run(model, tokenizer, device, False)}
        (OUT / f"categories_{name}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        for h in ("english", "server"):
            print(json.dumps({"name": name, "header": h, "categories": result[h]["categories"]["accuracy"],
                              "by_category": result[h]["categories"]["by_category"],
                              "cat_facts": result[h]["cat_facts"]["accuracy"]}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
