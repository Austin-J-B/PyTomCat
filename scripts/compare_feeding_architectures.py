"""Exposed synthetic architecture experiment, not operational bot validation.

Compares random/pretrained transformer against a GRU and CNN with the same
train-only CCC tokenizer and authored semantic-family splits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

import torch
from torch.nn import functional as F

from feeding_architecture_models import Classifier
from feeding_domain_model import CLS, SEP, Config, DomainBPE, clean
from feeding_semantic_families import build_cases
from pretrain_feeding_encoder import tensor_batch

ROOT = Path(__file__).resolve().parents[1]


def metrics(rows, probabilities, threshold=.5):
    counts = {k: 0 for k in ("tp", "fp", "tn", "fn")}
    for row, probability in zip(rows, probabilities):
        predicted, actual = probability >= threshold, bool(row["completed"])
        key = "tp" if predicted and actual else "fp" if predicted else "fn" if actual else "tn"
        counts[key] += 1
    tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
    return {**counts, "examples": len(rows), "accuracy": (tp + tn) / max(len(rows), 1),
            "completion_precision": tp / max(tp + fp, 1), "completion_recall": tp / max(tp + fn, 1),
            "completion_f1": 2*tp / max(2*tp + fp + fn, 1), "threshold": threshold}


def targets_batch(rows, ids):
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for index, row in enumerate(rows):
        mask[index, :len(row["target_mask"])] = torch.tensor(row["target_mask"], device=ids.device)
    return mask


@torch.inference_mode()
def predict(model, data, device):
    model.eval()
    result = []
    for start in range(0, len(data), 64):
        batch = data[start:start+64]
        ids = tensor_batch([r["tokens"] for r in batch], device)
        result.extend(model(ids, targets_batch(batch, ids)).float().softmax(-1)[:, 1].cpu().tolist())
    return result


def select_threshold(rows, probabilities):
    candidates = []
    for threshold in [.5, .6, .7, .8, .85, .9, .95, .98, .99, .995, .999]:
        result = metrics(rows, probabilities, threshold)
        if result["completion_precision"] >= .98 and result["tp"] > 0:
            candidates.append(result)
    return max(candidates, key=lambda r: (r["completion_recall"], r["completion_precision"]))["threshold"] if candidates else None


def load_agent_drafts(path, tokenizer, heldout_path):
    drafts=[json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not drafts or any(r.get("split") != "train" or r.get("review_status") not in {"agent_reviewed_draft", "luna_agent_draft"}
                         or type(r.get("completed")) is not bool or not isinstance(r.get("text"),str)
                         or not r.get("message_id") or "[target]" not in r["text"] for r in drafts):
        raise ValueError("Draft panel requires train-only agent-reviewed binary labels and explicit target mentions")
    if heldout_path.exists():
        heldout=[json.loads(line) for line in heldout_path.read_text(encoding="utf-8").splitlines()]
        heldout_ids={r["message_id"] for r in heldout}
        normalize=lambda text:re.sub(r"\s+"," ",clean(text)).strip()
        if heldout_ids & {r["message_id"] for r in drafts}:
            raise ValueError("Draft panel overlaps June validation message IDs")
        if {normalize(r["text"]) for r in heldout} & {normalize(r["text"]) for r in drafts}:
            raise ValueError("Draft panel overlaps June validation text after station marking")
    usable=[r for r in drafts if len(tokenizer.encode(r["text"]))+2 <= 128]
    if not usable:
        raise ValueError("No draft examples remain after length filtering")
    return usable,len(drafts)-len(usable)


def verify_recurrent_tokenizer(pretraining_report, tokenizer_file):
    if not pretraining_report.exists():
        raise ValueError("Recurrent pretraining report is required to verify tokenizer provenance")
    provenance=json.loads(pretraining_report.read_text(encoding="utf-8"))
    tokenizer_hash=hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
    if provenance.get("tokenizer_sha256") != tokenizer_hash:
        raise ValueError("Pretrained GRU and classifier tokenizers do not match")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "cache/feeding_language/architecture_pilot")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--pooling", choices=["mean", "target"], default="mean")
    parser.add_argument("--kinds", nargs="+", default=["transformer-random", "transformer-ccc", "bigru", "cnn"])
    parser.add_argument("--extra-checkpoint", type=Path,
                        help="Optional alternate encoder for kind transformer-denoise")
    parser.add_argument("--gru-hidden", type=int, default=None)
    parser.add_argument("--gru-pretrained", type=Path, help="Optional recurrent MLM backbone for bigru-ccc")
    parser.add_argument("--backbone-lr-scale", type=float, default=1.0,
                        help="Scale the encoder learning rate relative to the new classifier head")
    parser.add_argument("--agent-train-panel", type=Path,
                        help="Optional local first-pass draft station labels; research only")
    parser.add_argument("--agent-fraction", type=float, default=0.0,
                        help="Fraction of training draws from that train-only draft panel")
    args = parser.parse_args()
    if not 0 < args.backbone_lr_scale <= 1:
        parser.error("backbone learning-rate scale must be greater than zero and at most one")
    if not 0 <= args.agent_fraction <= .5 or bool(args.agent_train_panel) != bool(args.agent_fraction):
        parser.error("Supply a draft train panel and a fraction in (0, 0.5], or omit both")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda")
    pretrained_path = ROOT / "cache/feeding_language/ccc_pretrain"
    tokenizer = DomainBPE.load(pretrained_path / "tokenizer.json")
    checkpoint = torch.load(pretrained_path / "encoder.pt", map_location="cpu", weights_only=True)
    cfg = Config(**checkpoint["config"])
    data = build_cases()
    draft_rows=[]
    excluded_draft=0
    if args.agent_train_panel:
        june_path=ROOT / "cache/feeding_language/june_station_panel.jsonl"
        draft_rows,excluded_draft=load_agent_drafts(args.agent_train_panel,tokenizer,june_path)
    for rows in [*data.values(), draft_rows]:
        for row in rows:
            row["tokens"] = [CLS] + tokenizer.encode(row["text"]) + [SEP]
            marker = tokenizer.encode("[target]")
            row["target_mask"] = [False] * len(row["tokens"])
            for start in range(len(row["tokens"]) - len(marker) + 1):
                if row["tokens"][start:start+len(marker)] == marker:
                    row["target_mask"][start:start+len(marker)] = [True] * len(marker)
            assert any(row["target_mask"]) == row["target_present"]
            if len(row["tokens"]) > 128:
                raise ValueError("Window exceeds pretrained length")
    family_sets = {split: {r["family"] for r in rows} for split, rows in data.items()}
    assert not family_sets["train"] & family_sets["validation"]
    assert not family_sets["train"] & family_sets["test"]
    text_sets = {split: {r["text"] for r in rows} for split, rows in data.items()}
    assert not text_sets["train"] & text_sets["validation"]
    assert not text_sets["train"] & text_sets["test"]
    results = []
    for seed in args.seeds:
        for kind in args.kinds:
            torch.manual_seed(seed)
            rng = random.Random(seed)
            state = checkpoint["state_dict"] if kind == "transformer-ccc" else None
            if kind == "transformer-denoise":
                if args.extra_checkpoint is None:
                    parser.error("transformer-denoise requires --extra-checkpoint")
                alternate = torch.load(args.extra_checkpoint, map_location="cpu", weights_only=True)
                assert alternate["config"] == checkpoint["config"]
                state = alternate["state_dict"]
            model = Classifier(kind, cfg, state, pooling=args.pooling, gru_hidden=args.gru_hidden).to(device)
            if kind == "bigru-ccc":
                if args.gru_pretrained is None:
                    parser.error("bigru-ccc requires --gru-pretrained")
                provenance_path = args.gru_pretrained.parent / "report.json"
                verify_recurrent_tokenizer(provenance_path,pretrained_path / "tokenizer.json")
                recurrent = torch.load(args.gru_pretrained, map_location="cpu", weights_only=True)
                if recurrent["gru_hidden"] != model.gru_hidden or recurrent["width"] != cfg.width:
                    raise ValueError("Recurrent pretraining dimensions do not match classifier")
                model.embedding.load_state_dict({"weight":recurrent["state_dict"]["embedding.weight"]})
                model.rnn.load_state_dict({name.removeprefix("rnn."):value for name,value in recurrent["state_dict"].items() if name.startswith("rnn.")})
            backbone = [p for name,p in model.named_parameters() if not name.startswith("head.")]
            optimizer = torch.optim.AdamW([
                {"params":backbone,"lr":3e-4*args.backbone_lr_scale},
                {"params":model.head.parameters(),"lr":3e-4}], weight_decay=.01)
            best_loss, best_state = float("inf"), None
            clock = time.perf_counter()
            for step in range(1, args.steps + 1):
                model.train()
                batch = ([rng.choice(draft_rows) if rng.random() < args.agent_fraction else rng.choice(data["train"]) for _ in range(32)]
                         if draft_rows else rng.choices(data["train"], k=32))
                ids = tensor_batch([r["tokens"] for r in batch], device)
                labels = torch.tensor([int(r["completed"]) for r in batch], device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(ids, targets_batch(batch, ids)), labels)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite classifier loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                if step % 200 == 0 or step == args.steps:
                    probabilities = predict(model, data["validation"], device)
                    y = torch.tensor([int(r["completed"]) for r in data["validation"]], dtype=torch.float)
                    val_loss = F.binary_cross_entropy(torch.tensor(probabilities).clamp(1e-7, 1-1e-7), y).item()
                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            model.load_state_dict(best_state)
            validation_p = predict(model, data["validation"], device)
            test_p = predict(model, data["test"], device)
            threshold = select_threshold(data["validation"], validation_p)
            present = [(r,p) for r,p in zip(data["test"],test_p) if r["target_present"]]
            record = {"kind": kind, "seed": seed, "pooling": args.pooling, "parameters": sum(p.numel() for p in model.parameters()),
                      "gru_hidden": model.gru_hidden if kind.startswith("bigru") else None,
                      "backbone_lr_scale": args.backbone_lr_scale,
                      "agent_draft_fraction": args.agent_fraction,
                      "pretraining_checkpoint": str(args.gru_pretrained) if kind == "bigru-ccc" else None,
                      "pretraining_selected_step": recurrent.get("training_step") if kind == "bigru-ccc" else None,
                      "steps": args.steps, "training_seconds": time.perf_counter() - clock,
                      "validation_default": metrics(data["validation"], validation_p),
                      "test_default": metrics(data["test"], test_p),
                      "test_target_present": metrics([r for r,p in present], [p for r,p in present]),
                      "validation_selected_threshold": threshold,
                      "test_at_selected_threshold": metrics(data["test"], test_p, threshold) if threshold is not None else None}
            failures = [{"family": r["family"], "text": r["text"], "completed": r["completed"], "probability": p}
                        for r,p in zip(data["test"], test_p) if (p >= .5) != r["completed"]]
            (args.output / f"{kind}_{seed}_failures.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
            torch.save({"kind": kind, "pooling": args.pooling, "gru_hidden": model.gru_hidden if kind.startswith("bigru") else None,
                        "config": checkpoint["config"], "state_dict": best_state}, args.output / f"{kind}_{seed}.pt")
            results.append(record)
            print(json.dumps(record), flush=True)
            del model, optimizer
            torch.cuda.empty_cache()
    report = {"purpose": "Exploratory authored-family generalization; not real-channel feeding accuracy",
              "dataset": {split: {"instances": len(rows), "unique_texts": len(text_sets[split]),
                                    "families": len(family_sets[split]), "positive_instances": sum(r["completed"] for r in rows)}
                          for split, rows in data.items()},
              "tokenizer": "CCC training-only BPE; no new tokenizer fitting", "results": results,
              "agent_draft_training": {"fraction":args.agent_fraction,"used_decisions":len(draft_rows),
                                       "excluded_over_128_tokens":excluded_draft,
                                       "label_status":"first-pass agent-reviewed drafts, not human-adjudicated gold"} if draft_rows else None,
              "limits": ["Authored labels and artificial station markers do not validate real entity extraction.",
                         "Only 32/12/16 template families; repeated variants are not independent observations.",
                         "No photos, dates, unknown referents, or multi-message dialogue are evaluated.",
                         "Pretrained transformer has additional domain pretraining compute; total budgets are not matched.",
                         "Thresholds use synthetic validation only, not operational confidence calibration.",
                         "The 41 exposed router challenges and July-August real held-out data were not used by this experiment."]}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
