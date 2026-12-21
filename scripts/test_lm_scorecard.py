"""Unit checks for CCC Scorecard v1 (scripts/lm_scorecard.py) on tiny fake data.

No GPU and no member text: statistics and item rules use made-up strings; the scoring
tests build a random tiny model with a character tokenizer on CPU (skipped without torch).
"""
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_scorecard as sc  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


class TextRulesTest(unittest.TestCase):
    def test_generic_one_liners(self):
        for text in ("lol", "LMAOOO", "ok", "Same", "yes!", "hahaha", "😭😭", "...", "oh no"):
            self.assertTrue(sc.is_generic(text), text)
        for text in ("she was by the library", "lol she ate it all", "ok but where"):
            self.assertFalse(sc.is_generic(text), text)

    def test_buckets_match_bestof_mix(self):
        self.assertEqual(sc.bucket("lol ok"), "short")
        self.assertEqual(sc.bucket("one two three"), "mid")
        self.assertEqual(sc.bucket("a b c d e f"), "long")

    def test_cat_pattern_is_whole_word_and_case_blind(self):
        pat = sc.cat_pattern(["boots", "pencil 2"])
        self.assertTrue(sc.mentions_cat("Boots was out", pat))
        self.assertTrue(sc.mentions_cat("saw pencil 2!", pat))
        self.assertFalse(sc.mentions_cat("bootstrap", pat))

    def test_answer_types(self):
        self.assertIsNone(sc.answer_type("where is she"))
        self.assertEqual(sc.answer_type("where is she?"), "place")
        self.assertEqual(sc.answer_type("how many came?"), "number")
        self.assertEqual(sc.answer_type("how long was it?"), "time")
        self.assertEqual(sc.answer_type("when is the meeting?"), "time")
        self.assertEqual(sc.answer_type("lol ok. who fed them?"), "name")
        self.assertEqual(sc.answer_type("which cat was that?"), "name")
        self.assertEqual(sc.answer_type("is the door locked?"), "yes_no")
        self.assertEqual(sc.answer_type("what do you think?"), "open")
        # only the clause ending at the last "?" is typed; yes/no openings beat inner wh-words
        self.assertEqual(sc.answer_type("i saw him when i got home. is he ok?"), "yes_no")
        self.assertEqual(sc.answer_type("is there a map where we can see them?"), "yes_no")
        self.assertEqual(sc.answer_type("do you know when it starts?"), "time")

    def test_type_match(self):
        cats = sc.cat_pattern(["boots"])
        self.assertTrue(sc.type_match("time", "when?", "tomorrow at 5", cats))
        self.assertTrue(sc.type_match("number", "how many?", "like 3", cats))
        self.assertTrue(sc.type_match("place", "where?", "behind the library", cats))
        self.assertTrue(sc.type_match("name", "which cat?", "boots", cats))
        self.assertTrue(sc.type_match("yes_no", "is it?", "yeah it is", cats))
        self.assertFalse(sc.type_match("number", "how many?", "a lot?", cats))
        self.assertFalse(sc.type_match("place", "where?", "", cats))
        # no bare day abbreviations, quantities only for how long / how often
        self.assertFalse(sc.type_match("time", "when did she eat?", "i sat down", cats))
        self.assertFalse(sc.type_match("time", "when?", "I have 2 cats", cats))
        self.assertTrue(sc.type_match("time", "how long was she gone?", "like 2 hours", cats))
        self.assertTrue(sc.type_match("time", "when?", "saturday", cats))
        # names: a cat, a self-answer or a capitalised non-filler word
        self.assertFalse(sc.type_match("name", "who fed them?", "i'm not sure", cats))
        self.assertFalse(sc.type_match("name", "who fed them?", "idk Lol", cats))
        self.assertTrue(sc.type_match("name", "who fed them?", "i think Sarah did", cats))
        self.assertTrue(sc.type_match("name", "who can feed?", "me!", cats))

    def test_reply_shape_flags(self):
        self.assertTrue(sc.short("lol ok"))
        self.assertTrue(sc.yes_no_only("Yeah!"))
        self.assertFalse(sc.yes_no_only("yeah sure"))
        self.assertTrue(sc.repeats("i know i know i know"))
        self.assertTrue(sc.repeats("no no no"))
        self.assertFalse(sc.repeats("she came back to the porch"))


class GoldRuleTest(unittest.TestCase):
    def test_gold_if_any_id_convention_hashes_to_zero(self):
        def gold(s):
            return int(hashlib.sha256(s.encode()).hexdigest(), 16) % 10 == 0
        rows = [{"session_id": f"c_{n}", "reply_index": n % 7, "reply_source_id": str(10_000 + n)} for n in range(300)]
        for row in rows:
            expected = gold(f"{row['session_id']}:{row['reply_index']}") or gold(row["reply_source_id"])
            self.assertEqual(sc.is_gold(row), expected)
        share = sum(map(sc.is_gold, rows)) / len(rows)
        self.assertTrue(0.1 < share < 0.3, share)


class DistractorTest(unittest.TestCase):
    def pool(self):
        texts = ["she sat by the door all day", "he ran under the car again", "the bowl is empty now",
                 "lol", "she sat by the door all day", "they were fed at noon today", "nobody saw him there",
                 "we should check the trap", "it rained so hard on campus", "her eye looks better",
                 "the new kitten is shy", "boots is napping in the sun", "he followed me to class"]
        out = []
        for n, t in enumerate(texts):
            out.append({"id": f"s{n % 5}:{n}", "session_id": f"s{n % 5}", "channel": "a" if n != 12 else "b",
                        "text": t, "norm": sc.normalize(t), "bucket": sc.bucket(t), "generic": sc.is_generic(t),
                        "tokens": len(t) // 3})
        return out

    def test_constraints_and_determinism(self):
        pool = self.pool()
        item = pool[0]
        chosen = sc.choose_distractors(item, pool, k=7, seed=5)
        self.assertEqual(chosen, sc.choose_distractors(item, pool, k=7, seed=5))
        norms = [c["norm"] for c in chosen]
        self.assertEqual(len(set(norms)), len(norms))
        for c in chosen:
            self.assertEqual(c["channel"], item["channel"])
            self.assertEqual(c["bucket"], item["bucket"])
            self.assertNotEqual(c["session_id"], item["session_id"])
            self.assertFalse(c["generic"])
            self.assertNotEqual(c["norm"], item["norm"])
        gaps = [abs(c["tokens"] - item["tokens"]) for c in chosen]
        self.assertEqual(gaps, sorted(gaps))
        rest = [c for c in pool if c not in chosen and c["channel"] == "a" and c["bucket"] == item["bucket"]
                and c["session_id"] != item["session_id"] and not c["generic"] and c["norm"] != item["norm"]
                and c["norm"] not in norms]
        if rest and len(chosen) == 7:
            self.assertGreaterEqual(min(abs(c["tokens"] - item["tokens"]) for c in rest), max(gaps))


class StatisticsTest(unittest.TestCase):
    def test_tie_credit(self):
        self.assertEqual(sc.tie_credit([2.0, 1.0, 0.0]), 1.0)
        self.assertEqual(sc.tie_credit([1.0, 2.0]), 0.0)
        self.assertEqual(sc.tie_credit([2.0, 2.0, 2.0, 1.0]), 1 / 3)

    def test_ratio_metric_identity_draws(self):
        order = ["d1", "d2"]
        draws = np.tile(np.arange(2), (5, 1))
        m = sc.ratio_metric(["d1", "d2", "d2"], [1.0, 2.0, 3.0], [1.0, 1.0, 2.0], order, draws)
        self.assertAlmostEqual(m.point, 6.0 / 4.0)
        self.assertTrue(np.allclose(m.samples, 1.5))

    def test_counted_metric_point_matches_direct(self):
        texts = ["the cat sat", "the cat ran", "lol", "lol", "the cat sat"]
        days = ["a", "a", "b", "b", "c"]
        draws = sc.ev.day_bootstrap_draws(3, 50, 1)
        d2 = sc.counted_metric(days, texts, ["a", "b", "c"], draws, "distinct2")
        self.assertAlmostEqual(d2.point, sc.distinct2(texts))
        top = sc.counted_metric(days, texts, ["a", "b", "c"], draws, "top10")
        self.assertAlmostEqual(top.point, 1.0)
        self.assertEqual(d2.samples.shape, (50,))

    def test_badness_orientation(self):
        lower = sc.Metric(2.0, np.array([2.0, 2.1]))
        self.assertEqual(sc.badness("bpb_all", lower, None).point, 2.0)
        self.assertEqual(sc.badness("reply_acc_raw", sc.Metric(0.3, np.array([0.3])), None).point, -0.3)
        human = {"gen_short": sc.Metric(0.1, np.array([0.1, 0.2]))}
        b = sc.badness("gen_short", sc.Metric(0.4, np.array([0.4, 0.1])), human)
        self.assertAlmostEqual(b.point, 0.3)
        self.assertTrue(np.allclose(b.samples, [0.3, 0.1]))

    def test_verdicts(self):
        self.assertEqual(sc.verdict(np.array([-0.3, -0.2, -0.1])), "better")
        self.assertEqual(sc.verdict(np.array([0.1, 0.2, 0.3])), "worse")
        self.assertEqual(sc.verdict(np.array([-0.1, 0.2, 0.1])), "can't tell")

    def test_gate(self):
        def m(v):
            return sc.Metric(v, np.array([v]))
        good = {"c03": m(3.0), "c04": m(2.0), "c05": m(1.0), "d5_s43": m(2.1), "d1_s43": m(1.2)}
        self.assertEqual(sc.gate("bpb_all", good)["status"], "trusted")
        noisy = {**good, "d1_s43": m(1.5)}
        g = sc.gate("bpb_all", noisy)
        self.assertEqual(g["status"], "not trusted")
        self.assertTrue(g["ladder_ok"])
        self.assertFalse(g["seed_gaps_ok"])
        wrong = {**good, "c03": m(1.5)}
        self.assertFalse(sc.gate("bpb_all", wrong)["ladder_ok"])
        self.assertEqual(sc.gate("bpb_all", {"c03": m(1.0)})["status"], "not checked")


class FilesTest(unittest.TestCase):
    def test_split_sessions_skips_other_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.jsonl"
            rows = [{"id": "a_1", "split": "quiz", "msgs": []}, {"id": "a_2", "split": "test", "msgs": []},
                    {"id": "a_3", "split": "train", "msgs": []}]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            self.assertEqual([r["id"] for r in sc.split_sessions(path, "quiz")], ["a_1"])

    def test_leak_key_skips_short_stock_lines(self):
        self.assertIsNone(sc.leak_key("lol same"))
        self.assertIsNone(sc.leak_key("   ok   ok   ok   "))
        self.assertEqual(sc.leak_key("Her eye looks MUCH better today!"), "her eye looks much better today")

    def test_leak_scan_split_substring_and_locked_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sessions = root / "sessions.jsonl"
            rows = [{"id": "x_1", "split": "train", "msgs": [{"s": 1, "text": "Her eye looks MUCH better today"}]},
                    {"id": "x_2", "split": "val", "msgs": [{"s": 1, "text": "the trap is set by the shed"}]}]
            sessions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            pairs = root / "pairs.jsonl"
            pairs.write_text(json.dumps({"prompt": "A: hi there\nB: the trap is set by the shed!\nA: ok"}) + "\n"
                             + json.dumps({"split": "test", "chosen": "nobody fed the porch cats tonight"}) + "\n",
                             encoding="utf-8")
            keys = {"reply": {sc.leak_key("her eye looks much better today"), sc.leak_key("the trap is set by the shed")},
                    "other": {sc.leak_key("nobody fed the porch cats tonight")}}
            old_root = sc.ROOT
            sc.ROOT = root
            try:
                result = sc.leak_scan(keys, [("train", sessions, "train"), ("pairs", pairs, None)], log=lambda *_: None)
            finally:
                sc.ROOT = old_root
            self.assertEqual(result["files"][0]["matches"]["reply"], 1)   # val row not read
            self.assertEqual(result["files"][1]["matches"]["reply"], 1)   # word-aligned substring of a prompt
            self.assertEqual(result["files"][1]["matches"]["other"], 0)   # test-labelled row skipped
            self.assertEqual(result["files"][1]["rows"], 1)
            self.assertEqual(len(result["leaked"]), 2)
            index = sc.LeakIndex({sc.leak_key("the trap is set by the shed")})
            self.assertFalse(index.hits("not the trap is set by the shedding season"))

    def test_fresh_parts_drops_stale_parts(self):
        previous = {"name": "m", "fit": [1], "reply": [2], "gen": [3], "gen_settings": {}, "fact": [4],
                    "item_hashes": {"fit": "a", "reply": "b", "gen": "c", "fact": "d"}}
        card, kept = sc.fresh_parts(previous, {"fit": "a", "reply": "B", "gen": "C", "fact": "d"})
        self.assertEqual(set(kept), {"fit", "fact"})
        self.assertNotIn("reply", card)
        self.assertNotIn("gen_settings", card)
        self.assertEqual(card["fit"], [1])
        legacy, kept = sc.fresh_parts({"fit": [1], "items_manifest": {"fit": "a"}}, {"fit": "a"})
        self.assertEqual(kept, {})
        self.assertNotIn("fit", legacy)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class TinyModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import lm_train
        import pretrain_ccc_causal as pilot
        cls.torch, cls.lm, cls.pilot = torch, lm_train, pilot

    class CharTokenizer:
        SPECIAL = ["<pad>", "<bos>", "<eos>", "<eom>", "<re>", "<unk>", "<y2025>", "<#chat>",
                   "<s1>", "<s2>", "<s3>"]

        def __init__(self):
            self.vocab = self.SPECIAL + list("abcdefghijklmnopqrstuvwxyz .?")
            self.id = {t: i for i, t in enumerate(self.vocab)}

        def session_tokens(self, row, tags=True, known_cats=None):
            out = ["<bos>", "<y2025>"]
            if tags:
                out.append("<#chat>")
            for msg in row["msgs"]:
                out.append(f"<s{msg['s']}>")
                if msg.get("re"):
                    out.extend(["<re>", f"<s{msg['re']}>"])
                out.extend(list(msg["text"]))
                out.append("<eom>")
            return out + ["<eos>"]

        def tokens(self, text):
            return list(text)

        def encode(self, text):
            return [self.id[c] for c in text]

        def decode(self, tokens):
            return "".join(self.vocab[t] if isinstance(t, int) else t for t in tokens)

    def model(self, tokenizer, max_length=24, seed=0):
        cfg = self.pilot.CausalConfig(vocab_size=len(tokenizer.vocab), width=8, heads=2, layers=1,
                                      feedforward=16, max_length=max_length, dropout=0.0, variant="modern")
        self.torch.manual_seed(seed)
        return self.lm.build_model(cfg, tokenizer.id["<pad>"]).eval()

    def sessions(self):
        return [
            {"id": "c_1", "split": "val", "channel": "chat", "year": 2025, "day": "2025-01-01", "cats": [],
             "msgs": [{"s": 1, "text": "hello there"}, {"s": 2, "re": 1, "text": "hi back to you my friend ok"},
                      {"s": 1, "text": "ok"}]},
            {"id": "c_2", "split": "val", "channel": "chat", "year": 2025, "day": "2025-01-02", "cats": [],
             "msgs": [{"s": 2, "text": "good morning"}, {"s": 1, "text": ""}, {"s": 3, "text": "see you soon"}]},
        ]

    def test_per_message_bytes_equal_trainer_totals(self):
        tok = self.CharTokenizer()
        model = self.model(tok)
        rows = self.sessions()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sessions.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            index, _ = self.lm.index_sessions(path)
            whole = self.lm.evaluate_text_bytes(model, path, index, tok, [], self.torch.device("cpu"), 16, 10)
        flags = {r["id"]: [sc.ev.exact_round_trip(m["text"], tok, []) for m in r["msgs"]] for r in rows}
        for batch in (1, 3):
            per = sc.ev.text_bytes_per_message(model, rows, tok, self.torch.device("cpu"), 16, flags, batch)
            self.assertEqual(len(per), whole["messages"])
            self.assertEqual(sum(m["utf8_bytes"] for m in per), whole["utf8_bytes"])
            nll = sum(m["nll_nats"] for m in per)
            self.assertAlmostEqual(nll / (sc.ev.LN2 * whole["utf8_bytes"]), whole["bits_per_utf8_byte"], places=5)

    def test_fit_context_never_reaches_a_gold_message(self):
        tok = self.CharTokenizer()
        session = {"year": 2025, "channel": "chat",
                   "msgs": [{"s": 1, "text": "aa"}, {"s": 2, "text": "bb"}, {"s": 3, "text": "cc"},
                            {"s": 1, "text": "dd"}, {"s": 2, "re": 1, "text": "ee"}]}
        full = sc.fit_context(tok, session, 4, 3, 2, 1, 200)
        self.assertEqual([m["text"] for m in full], ["aa", "bb", "cc", "dd"])
        cut = sc.fit_context(tok, session, 4, 3, 2, 1, 200, blocked={1})
        self.assertEqual([m["text"] for m in cut], ["cc", "dd"])
        self.assertIsNone(sc.fit_context(tok, session, 4, 2, 2, 3, 200, blocked={3}))

    def test_reply_logps_match_unbatched(self):
        import lm_reply_judge as rj
        tok = self.CharTokenizer()
        model = self.model(tok, max_length=64)
        item = {"year": 2025, "channel": "chat", "speaker": 2, "re": 1,
                "context": [{"s": 1, "text": "where is he?"}]}
        examples = [rj.encode(tok, item, rj.reply_tokens(tok, item, t), 64) for t in ("by the door", "no", "he left")]
        got = sc.reply_logps(model, tok, examples, self.torch.device("cpu"), size=2)
        F = self.torch.nn.functional
        for (ids, s, e), (lp, n) in zip(examples, got):
            x = self.torch.tensor([ids])
            logp = F.log_softmax(model(x[:, :-1])[0].float(), -1)
            want = logp[s - 1:e].gather(1, x[0, s:e + 1][:, None]).sum().item()
            self.assertAlmostEqual(lp, want, places=4)
            self.assertEqual(n, e - s + 1)
            self.assertEqual(ids[e], tok.id["<eom>"])

    def test_score_reply_credits(self):
        tok = self.CharTokenizer()
        model = self.model(tok, max_length=64)
        items = [{"id": "c_1:1", "day": "2025-01-01", "year": 2025, "channel": "chat", "speaker": 2, "re": 1,
                  "context": [{"s": 1, "text": "where is he?"}], "candidates": ["by the door", "no", "he left"]}]
        rows = sc.score_reply(model, tok, items, self.torch.device("cpu"), 64, batch=4)
        self.assertEqual(len(rows[0]["lp"]), 3)
        for key in ("credit_raw", "credit_pmi", "credit_mix"):
            self.assertIn(rows[0][key], (0.0, 1.0, 0.5, 1 / 3))

    def test_sampler_rules_seed_and_batch_invariance(self):
        tok = self.CharTokenizer()
        model = self.model(tok, max_length=40, seed=3)
        item = {"year": 2025, "channel": "chat", "speaker": 2, "re": 1, "context": [{"s": 1, "text": "hi?"}]}
        prefix = sc.gen_prefix(tok, item)
        self.assertEqual(prefix[-3:], ["<s2>", "<re>", "<s1>"])
        settings = {"samples": 1, "temperature": 1.0, "top_p": 0.95, "max_tokens": 12, "seed": 0}
        seeds = [11, 12, 13, 14, 15]
        a = sc.sample_replies(model, tok, [prefix] * 5, settings, seeds, self.torch.device("cpu"), rows_per_batch=1)
        b = sc.sample_replies(model, tok, [prefix] * 5, settings, seeds, self.torch.device("cpu"), rows_per_batch=4)
        self.assertEqual(a, b)
        forbidden = {"<pad>", "<bos>", "<eos>", "<re>", "<s1>", "<s2>", "<s3>"}
        for row in a:
            self.assertFalse(forbidden & set(row["tokens"]))
            if row["eom"]:
                self.assertEqual(row["tokens"][-1], "<eom>")
                self.assertNotIn("<eom>", row["tokens"][:-1])
            else:
                self.assertEqual(len(row["tokens"]), settings["max_tokens"])

    def test_checkpoint_metrics_end_to_end(self):
        tok = self.CharTokenizer()
        gen = [{"id": "g1", "day": "2025-01-01", "context": [{"s": 1, "text": "when?"}], "parent": 0,
                "answer_type": "time", "context_has_cat": False, "real": "tomorrow"},
               {"id": "g2", "day": "2025-01-02", "context": [{"s": 1, "text": "ok"}], "parent": 0,
                "answer_type": "statement", "context_has_cat": False, "real": "ok then"}]
        card = {"gen": [{"id": "g1", "samples": [{"text": "tomorrow at noon", "eom": True},
                                                 {"text": "no", "eom": False},
                                                 {"text": "", "eom": True, "attachment": True}]},
                        {"id": "g2", "samples": [{"text": "lol", "eom": True}, {"text": "lol", "eom": True},
                                                 {"text": "\U0001F62D", "eom": True}]}],
                "reply": [{"id": "r1", "day": "2025-01-01", "credit_raw": 1.0, "credit_pmi": 0.0, "credit_mix": 0.5,
                           "lp0": [-2.0, -1.0], "n": [1, 1]}],
                "fact": [{"id": "f1", "cat": "boots", "correct": 1.0}, {"id": "f2", "cat": "eggs", "correct": 0.0},
                         {"id": "f3", "cat": "eggs", "correct": 0.0}]}
        items = {"gen": gen, "reply": [{"id": "r1", "day": "2025-01-01"}],
                 "fact": [{"id": "f1", "cat": "boots"}, {"id": "f2", "cat": "eggs"},
                          {"id": "f3", "cat": "eggs", "leaked": True}], "fit": []}
        cats = sc.cat_pattern(["boots"])
        rep = sc.build_report({"m": card}, items, cats, None, resamples=20)
        t = rep["table"]
        self.assertAlmostEqual(t["gen_truncated"]["m"]["value"], 1 / 6)
        self.assertAlmostEqual(t["gen_type_match"]["m"]["value"], 1 / 3)
        self.assertAlmostEqual(t["gen_short"]["_human"]["value"], 1.0)
        self.assertAlmostEqual(t["gen_short"]["m"]["value"], 0.75)      # empty samples left out
        self.assertAlmostEqual(t["gen_empty"]["m"]["value"], 2 / 6)
        self.assertAlmostEqual(t["gen_attachment"]["m"]["value"], 1 / 6)
        self.assertAlmostEqual(t["gen_empty"]["_human"]["value"], 0.0)
        self.assertAlmostEqual(t["fact_acc"]["m"]["value"], 0.5)        # leaked f3 left out
        self.assertAlmostEqual(t["fact_acc_all"]["m"]["value"], 1 / 3)
        self.assertAlmostEqual(t["reply_acc_mix"]["m"]["value"], 0.5)
        self.assertAlmostEqual(t["reply_acc_nocontext"]["m"]["value"], 0.0)
        self.assertNotIn("reply_acc_nocontext", rep["gate"])
        self.assertEqual(rep["gate"]["fact_acc"]["status"], "not checked")
        self.assertIn("CCC Scorecard v1", sc.report_markdown(rep))


if __name__ == "__main__":
    unittest.main()
