"""Boundary, provenance, loss and initialization checks for exact replies."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_exact_replies as exact
import lm_train as lm
from lm_build_reply_pairs import reply_references
from lm_train_exact_replies import initialize, training_batch


class ToyTokenizer:
    def __init__(self):
        self.vocab = ["<pad>", "<bos>", "<y2025>", "<#chat>", "<re>", "<eom>",
                      "<eos>", "<photo>", "<img>", exact.TARGET, "old", "other", "reply",
                      "future", "cat"] + [f"<s{i}>" for i in range(1, 9)]
        self.id = {t: i for i, t in enumerate(self.vocab)}

    def session_tokens(self, session, tags=True, known_cats=None):
        out = ["<bos>", "<y2025>"] + (["<#chat>"] if tags else [])
        for m in session["msgs"]:
            out.append(f"<s{m['s']}>")
            if m.get("re"):
                out += ["<re>", f"<s{m['re']}>"]
            out += m["text"].split()
            if m.get("photo"):
                out += ["<photo>", "cat"]
            out.append("<eom>")
        return out + ["<eos>"]

    def decode(self, ids):
        return " ".join(self.vocab[i] if isinstance(i, int) else i for i in ids)


class ExactReplyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tok = ToyTokenizer()
        self.session = {"id": "9_100", "split": "val", "channel": "chat", "year": 2025,
            "day": "2025-01-02", "cats": ["cat"], "msgs": [
                {"source_id": "100", "s": 1, "text": "old"},
                {"source_id": "101", "s": 1, "text": "other"},
                {"source_id": "102", "s": 2, "text": "reply", "re": 1, "reply_to_id": "100"},
                {"source_id": "103", "s": 3, "text": "future", "photo": ["cat"]}]}

    def tearDown(self):
        self.tmp.cleanup()

    def dataset(self, session=None, records=None, length=32, reserve=8):
        session = session or self.session
        source, pairs = self.root / "sessions.jsonl", self.root / "val.jsonl"
        source.write_text(json.dumps(session) + "\n", encoding="utf-8")
        refs = reply_references(session)[0] if records is None else records
        pairs.write_text("".join(json.dumps(r) + "\n" for r in refs), encoding="utf-8")
        cache = lm.TokenCache.build(source, [0], self.tok)
        dataset = exact.ExactReplies(source, [(100, 0)], pairs, self.tok, cache,
                                     length, reserve, session["split"])
        return dataset

    def test_marks_exact_parent_not_latest_message_by_same_speaker(self):
        ds = self.dataset()
        ex = ds.example(ds.references[0])
        names = [self.tok.vocab[t] for t in ex["prefix"]]
        p = names.index(exact.TARGET)
        self.assertEqual(names[p:p+4], [exact.TARGET, "<s1>", "old", "<eom>"])
        self.assertEqual(names[-3:], ["<s2>", "<re>", "<s1>"])
        self.assertNotIn("future", names)
        self.assertNotIn("<photo>", names)
        self.assertNotIn("reply", names)
        self.assertEqual(ex["target"], [self.tok.id["reply"], self.tok.id["<eom>"]])

    def test_unmarked_ablation_only_removes_marker(self):
        ds = self.dataset()
        ref = ds.references[0]
        marked = ds.example(ref)
        unmarked = ds.example(ref, marked=False)
        self.assertEqual([t for t in marked["prefix"] if t != self.tok.id[exact.TARGET]],
                         unmarked["prefix"])
        self.assertEqual(marked["target"], unmarked["target"])

    def test_parent_content_ablation_retains_other_context_and_target(self):
        ds = self.dataset()
        ex = ds.example(ds.references[0], remove_parent_content=True)
        self.assertNotIn(self.tok.id["old"], ex["prefix"])
        self.assertIn(self.tok.id["other"], ex["prefix"])
        self.assertEqual(ex["target"], ds.example(ds.references[0])["target"])

    def test_prompt_uses_fixed_reserve_and_never_target_length(self):
        ds = self.dataset(length=20, reserve=8)
        prefix = ds.example(ds.references[0])["prefix"]
        changed = json.loads(json.dumps(self.session))
        changed["msgs"][2]["text"] = "reply reply reply reply"
        ds2 = self.dataset(changed, length=20, reserve=8)
        self.assertEqual(prefix, ds2.example(ds2.references[0])["prefix"])
        self.assertLessEqual(len(prefix) + 8, 21)

    def test_overlong_parent_is_excluded_instead_of_dropped_or_truncated(self):
        changed = json.loads(json.dumps(self.session))
        changed["msgs"][0]["text"] = " ".join(["old"] * 20)
        with self.assertRaisesRegex(ValueError, "No eligible"):
            self.dataset(changed, length=20, reserve=8)

    def test_overlong_response_is_not_truncated(self):
        changed = json.loads(json.dumps(self.session))
        changed["msgs"][2]["text"] = " ".join(["reply"] * 8)
        with self.assertRaisesRegex(ValueError, "No eligible"):
            self.dataset(changed, reserve=8)

    def test_source_id_mismatch_is_rejected(self):
        records = reply_references(self.session)[0]
        records[0]["target_source_id"] = "101"
        with self.assertRaisesRegex(ValueError, "IDs disagree"):
            self.dataset(records=records)

    def test_cross_split_index_is_rejected(self):
        records = reply_references(self.session)[0]
        records[0]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "different split"):
            self.dataset(records=records)

    def test_missing_session_is_rejected(self):
        records = reply_references(self.session)[0]
        records[0]["session_id"] = "9_999"
        with self.assertRaisesRegex(ValueError, "outside this source split"):
            self.dataset(records=records)

    def test_response_only_batch_masks_every_context_target(self):
        ds = self.dataset()
        ex = ds.example(ds.references[0])
        x, y, groups, raw = training_batch(None, None, ds, random.Random(42),
            {"reply": 1}, "response", self.tok, torch.device("cpu"))
        start = len(ex["prefix"]) - 1
        self.assertTrue(y[0, :start].eq(-100).all())
        self.assertEqual(y[0, start:].tolist(), ex["target"])
        self.assertEqual(raw["reply"], len(ex["prefix"]) + len(ex["target"]) - 1)
        self.assertEqual(groups, ["reply"])
        self.assertEqual(x[0, :len(ex["prefix"])].tolist(), ex["prefix"])

    def test_resume_random_state_repeats_exact_reply_draws(self):
        ds = self.dataset()
        rng = random.Random(42)
        state = rng.getstate()
        first = ds.sample(rng)
        rng.setstate(state)
        self.assertEqual(ds.sample(rng), first)

    def test_dense_loss_weight_does_not_shrink_with_conversation_length(self):
        for length in (2, 20):
            logits = torch.zeros(2, length, 3, requires_grad=True)
            with torch.no_grad():
                logits[1, :, 0] = 2
            targets = torch.zeros(2, length, dtype=torch.long)
            targets[1, 1:] = -100
            loss, detail = exact.stream_loss(logits, targets, ["conversation", "dense"],
                                             {"conversation": 0.75, "dense": 0.25})
            expected = 0.75 * torch.log(torch.tensor(3.)) + 0.25 * torch.log(1 + 2 * torch.exp(torch.tensor(-2.)))
            torch.testing.assert_close(loss, expected)
            loss.backward()
            self.assertEqual(logits.grad[1, 1:].abs().sum().item(), 0)
            self.assertEqual(detail["dense"]["weight"], 0.25)

    def test_initialization_keeps_every_old_weight_and_only_adds_one_token(self):
        base_path = self.root / "base.json"
        base_path.write_text("{}", encoding="utf-8")
        cfg = lm.pilot.CausalConfig(vocab_size=len(self.tok.vocab) - 1, width=16,
            heads=2, layers=1, feedforward=32, max_length=32, dropout=0, variant="modern")
        old = lm.build_model(cfg, self.tok.id["<pad>"])
        path = self.root / "model.pt"
        torch.save({"config": lm.asdict(cfg), "state_dict": old.state_dict(),
                    "input_sha256": {"tokenizer": lm.sha256_file(base_path)}, "step": 20}, path)
        new, untied, step = initialize(path, base_path, self.tok, 42)
        self.assertFalse(untied)
        self.assertEqual(step, 20)
        for name, value in old.state_dict().items():
            got = new.state_dict()[name]
            torch.testing.assert_close(got[:len(value)] if name in {"token.weight", "bias"} else got, value)
        self.assertEqual(sum(p.numel() for p in new.parameters()) - sum(p.numel() for p in old.parameters()), 17)

    def test_chat_uses_training_prefix_format_and_marks_last_user_message(self):
        session = {**self.session, "msgs": self.session["msgs"][:2]}
        prefix = exact.chat_prefix(self.tok, session, 2, 32, 8)
        p = prefix.index(exact.TARGET)
        self.assertEqual(prefix[p:p+4], [exact.TARGET, "<s1>", "other", "<eom>"])
        self.assertEqual(prefix[-3:], ["<s2>", "<re>", "<s1>"])

    def test_panel_excludes_exact_training_answers(self):
        ds = self.dataset()
        source = self.root / "sessions.jsonl"
        train = {**self.session, "id": "9_999", "split": "train",
                 "msgs": [{"s": 1, "text": "reply"}]}
        with source.open("ab") as fh:
            offset = fh.tell()
            fh.write((json.dumps(train) + "\n").encode())
        self.assertEqual(exact.fixed_panel(ds, source, [(999, offset)]), [])

    def test_reply_metric_scores_same_targets_and_detects_parent_information(self):
        ds = self.dataset()
        ref = ds.references[0]
        tok = self.tok

        class ParentAwareModel(torch.nn.Module):
            def forward(self, ids):
                out = torch.zeros((*ids.shape, len(tok.vocab)))
                if tok.id["old"] in ids[0]:
                    out[:, :, tok.id["reply"]] = 3
                    out[:, :, tok.id["<eom>"]] = 3
                return out

        result = exact.score_panel(ParentAwareModel(), ds,
            [{**ref.__dict__, "separate_train_day": True}], torch.device("cpu"))
        self.assertEqual(result["overall"]["target_tokens"], 2)
        self.assertGreater(result["overall"]["parent_content_gain_nats_per_token"], 0)
        self.assertEqual(result["separate_train_day_subset"]["events"], 1)


if __name__ == "__main__":
    unittest.main()
