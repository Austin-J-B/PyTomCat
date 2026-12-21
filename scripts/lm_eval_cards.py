"""Does a model use a Catabase card in its context? Facts quiz under three prompts.

Each quiz statement ("aago is the solid gray kitten ...", true vs 3 foils) is scored
after a header in the training format, <bos> <year> <#other> <cats> name, then:
  none    no card
  card    <0x03> the cat's own Catabase card <0x03>
  wrong   another cat's card (control: a model that reads the card gets worse)
Accuracy = true statement has the highest summed log likelihood (chance 25%).
Only aggregate numbers are printed.

    .venv/Scripts/python.exe scripts/lm_eval_cards.py --checkpoint A/model.pt --checkpoint B/model.pt
"""
import argparse, json, random, sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_sample
from lm_train import load_cards
from lm_tokenizer import Tokenizer, SP

PRIVATE = Path("cache/tomcat_lm")


@torch.inference_mode()
def scores(model, prefix, statements, device):
    """Summed log likelihood of each statement + <eom> after prefix (one padded batch)."""
    seqs = [prefix + s for s in statements]
    w = max(map(len, seqs))
    x = torch.zeros((len(seqs), w), dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s)
    x = x.to(device)
    logp = F.log_softmax(model(x[:, :-1]).float(), -1)
    out = []
    for i, s in enumerate(seqs):
        t = torch.tensor(s[len(prefix):], device=device)
        out.append(logp[i, len(prefix) - 1:len(s) - 1].gather(1, t[:, None]).sum().item())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--quiz", type=Path, default=PRIVATE / "cat_facts_quiz" / "cat_facts_quiz.jsonl")
    ap.add_argument("--cards", type=Path, default=PRIVATE / "catabase" / "catabase_lines.jsonl")
    ap.add_argument("--card-tokens", type=int, default=56)
    ap.add_argument("--card-tag", default="<0x03>")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    tok = Tokenizer.load(PRIVATE / "corpus_v2" / "tokenizer_6000.json")
    cards = load_cards(args.cards, tok, args.card_tokens)
    items = [json.loads(l) for l in args.quiz.open(encoding="utf-8") if l.strip()]
    items = [it for it in items if it["cat"].lower() in cards]
    if args.limit and len(items) > args.limit:
        items = random.Random(0).sample(items, args.limit)
    names = sorted(cards)
    rng = random.Random(1)
    wrong = {c: rng.choice([n for n in names if n != c]) for c in names}
    tag = tok.id[args.card_tag]
    dev = torch.device(args.device)
    results = {}
    for path in args.checkpoint:
        model, _ = lm_sample.load_model(path, tok, dev)
        model.eval()
        acc = {"none": [], "card": [], "wrong": []}
        per_field = {}
        for it in items:
            cat = it["cat"].lower()
            head = [tok.id["<bos>"], tok.id.get(f"<y{it['day'][:4]}>", tok.id["<unk>"]), tok.id["<#other>"],
                    tok.id["<cats>"]] + [tok.id[t] for t in tok._bpe(SP + cat)]
            statements = [tok.encode(s) + [tok.id["<eom>"]] for s in [it["true"], *it["foils"]]]
            for cond, extra in (("none", []), ("card", [tag] + cards[cat] + [tag]),
                                ("wrong", [tag] + cards[wrong[cat]] + [tag])):
                v = scores(model, head + extra + [tok.id["<s1>"]], statements, dev)
                ok = float(v[0] > max(v[1:]))
                acc[cond].append(ok)
                per_field.setdefault(it["field"], {}).setdefault(cond, []).append(ok)
        res = {c: sum(v) / len(v) for c, v in acc.items()}
        res["per_field"] = {f: {c: round(sum(v) / len(v), 3) for c, v in d.items()} | {"n": len(d["none"])}
                            for f, d in sorted(per_field.items())}
        results[str(path)] = res
        print(f"{path}: items {len(items)}  no card {res['none']:.3f}  own card {res['card']:.3f}"
              f"  wrong card {res['wrong']:.3f}", flush=True)
        for f, d in res["per_field"].items():
            print(f"    {f:14s} n={d['n']:4d}  none {d['none']:.2f}  card {d['card']:.2f}  wrong {d['wrong']:.2f}")
        del model
    if args.output:
        args.output.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
