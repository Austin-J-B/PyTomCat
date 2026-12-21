"""Private, CPU-only evaluation of held-out photo decisions and cat labels.

This is an offline research metric, not an image classifier or Discord sender.
It prints aggregates only; session text and individual predictions stay private.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F

import lm_train
import pretrain_ccc_causal as pilot
from lm_tokenizer import SP, Tokenizer


def atom(tokenizer, cat):
    """Return the single space-prefixed protected cat token, if present."""
    cat = str(cat).strip().lower()
    if cat not in tokenizer.protected:
        return None
    pieces = tokenizer._bpe(SP + cat)
    return tokenizer.id[pieces[0]] if len(pieces) == 1 and pieces[0] in tokenizer.id else None


def train_photo_frequencies(path, tokenizer):
    counts = collections.Counter()
    for row in lm_train.read_jsonl(path):
        if row.get("split") != "train":
            continue
        for msg in row.get("msgs", []):
            for cat in set(str(c).strip().lower() for c in msg.get("photo", [])):
                if atom(tokenizer, cat) is not None:
                    counts[cat] += 1
    return counts


def events(row, tokenizer, context):
    """Yield observed decisions; the snapshot never includes the target photo."""
    header = {**row, "msgs": [], "cats": []}
    history = [tokenizer.id[t] for t in tokenizer.session_tokens(header, tags=True)[:-1]]
    for msg in row.get("msgs", []):
        prefix = [f"<s{msg['s']}>"]
        if msg.get("re"):
            prefix += ["<re>", f"<s{msg['re']}>"]
        history.extend(tokenizer.id[t] for t in prefix)
        history.extend(tokenizer.encode(msg.get("text", "")))
        cats = tuple(dict.fromkeys(str(c).strip().lower() for c in msg.get("photo", []) if str(c).strip()))
        if cats:
            yield {"history": history[-context:], "cats": cats, "is_photo": True}
            history.append(tokenizer.id["<photo>"])
            for cat in cats:
                history.extend(tokenizer.id[t] for t in tokenizer._bpe(SP + cat))
        elif msg.get("img"):
            # An unlabelled attachment is neither a known cat photo nor a
            # text-only negative. It is still available to subsequent turns.
            history.append(tokenizer.id["<img>"])
        else:
            yield {"history": history[-context:], "cats": (), "is_photo": False}
        history.append(tokenizer.id["<eom>"])
        history = history[-context:]


def reservoir_add(items, seen, item, limit, rng):
    if not limit or len(items) < limit:
        items.append(item)
    else:
        idx = rng.randrange(seen)
        if idx < limit:
            items[idx] = item


def sample_events(path, tokenizer, split, context, limit, seed):
    rng = random.Random(seed)
    samples = {True: [], False: []}
    totals = collections.Counter()
    excluded_unknown = 0
    for row in lm_train.read_jsonl(path):
        if row.get("split") != split:
            continue
        excluded_unknown += sum(bool(m.get("img")) and not m.get("photo") for m in row.get("msgs", []))
        for event in events(row, tokenizer, context):
            label = event["is_photo"]
            totals[label] += 1
            reservoir_add(samples[label], totals[label], event, limit, rng)
    return samples, totals, excluded_unknown


@torch.inference_mode()
def last_logits(model, history):
    ids = torch.tensor([history], dtype=torch.long, device="cpu")
    return model(ids)[0, -1].float()


def choose_foils(target, all_cats, frequencies, count, rng):
    candidates = [c for c in frequencies if c not in all_cats]
    candidates.sort(key=lambda c: (abs(math.log1p(frequencies[c]) - math.log1p(frequencies.get(target, 0))), c))
    # Similar observed training-photo frequencies; no held-out frequency used.
    nearest = candidates[:max(count, 8)]
    return rng.sample(nearest, count) if len(nearest) >= count else []


@torch.inference_mode()
def evaluate(model, tokenizer, samples, totals, frequencies, context, seed=17, foil_count=3):
    model.eval()
    rng = random.Random(seed)
    photo_id = tokenizer.id["<photo>"]
    count_total = totals[True] + totals[False]
    # Reweight stratified photo/no-attachment samples to the original held-out
    # prevalence; this allows probability calibration on an imbalanced corpus.
    calibration = [{"weight": 0.0, "predicted": 0.0, "positive": 0.0} for _ in range(10)]
    marker = {"brier": 0.0, "log_loss": 0.0, "evaluated_weight": 0.0}
    class_means = {}
    correct = []
    by_cat = collections.defaultdict(list)
    unsupported = no_foils = 0
    for label in (False, True):
        points = samples[label]
        p_sum = 0.0
        for event in points:
            probs = F.softmax(last_logits(model, event["history"]), dim=0)
            p = float(probs[photo_id])
            p_sum += p
            weight = totals[label] / (count_total * len(points)) if count_total and points else 0.0
            marker["brier"] += weight * (p - int(label)) ** 2
            marker["log_loss"] += weight * (-math.log(max(1e-12, p if label else 1 - p)))
            marker["evaluated_weight"] += weight
            b = calibration[min(9, int(p * 10))]
            b["weight"] += weight
            b["predicted"] += weight * p
            b["positive"] += weight * int(label)
            if not label:
                continue
            history = event["history"] + [photo_id]
            true_set = set(event["cats"])
            for cat in event["cats"]:
                actual = atom(tokenizer, cat)
                if actual is None:
                    unsupported += 1
                    history.extend(tokenizer.id[t] for t in tokenizer._bpe(SP + cat))
                    continue
                foils = choose_foils(cat, true_set, frequencies, foil_count, rng)
                if not foils:
                    no_foils += 1
                else:
                    logits = last_logits(model, history[-context:])
                    values = [float(logits[actual])] + [float(logits[atom(tokenizer, f)]) for f in foils]
                    best = max(values)
                    winners = [i for i, value in enumerate(values) if abs(value - best) < 1e-8]
                    credit = 1.0 / len(winners) if 0 in winners else 0.0
                    correct.append(credit)
                    by_cat[cat].append(credit)
                # Multi-cat photos are scored in recorded order, conditional
                # on earlier true labels, not as a complete generated set.
                history.append(actual)

        class_means["photo" if label else "no_attachment"] = p_sum / len(points) if points else None
    complete = bool(samples[True]) and bool(samples[False]) and bool(count_total)
    bins = []
    for i, b in enumerate(calibration):
        if b["weight"]:
            bins.append({"lower": i / 10, "upper": (i + 1) / 10, "weight": b["weight"],
                         "mean_probability": b["predicted"] / b["weight"],
                         "observed_fraction": b["positive"] / b["weight"]})
    marker.update({"photo_prevalence": totals[True] / count_total if count_total else None,
                   "photo_messages": totals[True], "no_attachment_messages": totals[False],
                   "sampled_photo_messages": len(samples[True]), "sampled_no_attachment_messages": len(samples[False]),
                   "mean_predicted_photo_probability": class_means,
                   "calibration_bins": bins if complete else [],
                   "brier": marker["brier"] if complete else None,
                   "log_loss": marker["log_loss"] if complete else None})
    marker.pop("evaluated_weight")
    return {"marker": marker,
            "cat_identity_given_photo": {"items": len(correct), "cats": len(by_cat),
                "accuracy": sum(correct) / len(correct) if correct else None,
                "macro_cat_accuracy": sum(sum(v) / len(v) for v in by_cat.values()) / len(by_cat) if by_cat else None,
                "chance": 1 / (foil_count + 1), "unsupported_cat_labels": unsupported,
                "no_eligible_foils": no_foils, "foil_count": foil_count},
            "limitations": [
                "Photo labels include human labels and automatic guesses; identification errors remain possible.",
                "Generic/unidentified image attachments are excluded from both marker classes.",
                "Cat ranking is conditional on a known photo marker and, for multi-cat photos, earlier true labels.",
                "Foils are sampled from cats observed in training photos and roughly matched by training photo frequency.",
                "The marker probability is a next-token probability after real held-out member text, not evidence the model can generate an appropriate joke or photo.",
                "Random labeled image selection does not evaluate photo pose or visual fit.",
                "Photo/no-attachment samples are reweighted to their held-out prevalence; very small samples give noisy calibration."]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, default=lm_train.PRIVATE / "corpus")
    ap.add_argument("--split", choices=["val", "quiz", "test"], default="val")
    ap.add_argument("--limit-per-class", type=int, default=500, help="stratified random sample per class; 0 uses all")
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    if args.limit_per_class < 0:
        ap.error("limit-per-class must be nonnegative")
    tokenizer = Tokenizer.load(args.tokenizer)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    hashes = checkpoint.get("input_sha256", {})
    paths = {"tokenizer": args.tokenizer, "sessions": args.corpus / "sessions.jsonl",
             "tokenizer_code": Path(__file__).resolve().parent / "lm_tokenizer.py",
             "model_code": Path(pilot.__file__), "trainer_code": Path(lm_train.__file__)}
    for name, path in paths.items():
        if name not in hashes or lm_train.sha256_file(path) != hashes[name]:
            raise ValueError(f"Checkpoint lacks a matching {name} hash; evaluation is not reproducible")
    cfg = pilot.CausalConfig(**checkpoint["config"])
    if cfg.vocab_size != len(tokenizer.vocab):
        raise ValueError("Checkpoint vocabulary size does not match tokenizer")
    output_embeddings = checkpoint.get("output_embeddings", "tied")
    if output_embeddings not in {"tied", "untied"}:
        raise ValueError("Unsupported checkpoint output embeddings")
    pad = checkpoint.get("pad_id", tokenizer.id["<pad>"])
    if pad != tokenizer.id["<pad>"]:
        raise ValueError("Checkpoint padding token differs from tokenizer")
    model = lm_train.build_model(cfg, pad, untied_output=output_embeddings == "untied")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    torch.set_num_threads(2)
    sessions_path = args.corpus / "sessions.jsonl"
    frequencies = train_photo_frequencies(sessions_path, tokenizer)
    samples, totals, unknown = sample_events(sessions_path, tokenizer, args.split, cfg.max_length,
                                             args.limit_per_class, args.seed)
    report = evaluate(model, tokenizer, samples, totals, frequencies, cfg.max_length, args.seed)
    report.update({"split": args.split, "seed": args.seed, "checkpoint_sha256": lm_train.sha256_file(args.checkpoint),
                   "input_sha256": {k: hashes[k] for k in paths}, "generic_image_messages_excluded": unknown})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
