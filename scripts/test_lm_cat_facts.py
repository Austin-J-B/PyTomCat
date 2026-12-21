"""Checks for the cat-facts quiz builder rules and scorer (CPU only, tiny fake data, no API calls)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_build_cat_facts_quiz as build
import lm_eval_cat_facts as evalc
import lm_eval_quiz as evalq


def record(location="", sheet=None, profile=None):
    prof = {"location": location, **(profile or {})}
    return {"profile": prof, "sheet": sheet or {}, "csv": {}}


RECORDS = {
    "alpha": record("Library steps", {"Physical Description": "Solid gray coat with blue eyes.",
                                      "Tell apart from": "Beta and Gamma are similar.",
                                      "Other cats": "Gamma is her sister.",
                                      "Common nicknames": "Al, Ace"}),
    "beta": record("Dining hall dock", {"Physical Description": "Orange tabby with a white chest.",
                                        "Tell apart from": "Gamma is a gray tabby too.",
                                        "Common nicknames": "Bee"}),
    "gamma": record("Library steps", {"Physical Description": "Black cat with a torn ear.",
                                      "Common nicknames": "Gam"}),
    "delta": record("", {"Physical Description": "Tiny calico with a pink nose."}),
}


class FakeTokenizer:
    """Maps words to ids in a fixed range; control tokens match what the real tokenizer provides."""

    def __init__(self):
        self.id = {"<unk>": 0, "<bos>": 1, "<s1>": 2, "<eom>": 3, "<y2025>": 4}

    def encode(self, text):
        return [10 + sum(map(ord, w)) % 50 for w in text.split()]


class FakeLM(torch.nn.Module):
    def __init__(self, vocab=64, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.cfg = SimpleNamespace(max_length=24)
        self.emb = torch.nn.Embedding(vocab, 8)
        self.head = torch.nn.Linear(8, vocab)

    def forward(self, x):
        return self.head(self.emb(x))


def item(cat, field, template, true, foils, day="2025-01-01"):
    fill = lambda s: template.replace("{x}", s)
    return {"cat": cat, "field": field, "day": day, "template": template,
            "true": fill(true), "foils": [fill(f) for f in foils],
            "slot_true": true, "slot_foils": foils, "split": "facts"}


class BuilderRules(unittest.TestCase):
    def setUp(self):
        self.idx = build.Index(RECORDS)

    def check(self, field, template, true, foils, cat="alpha"):
        return build.check_item({"field": field, "template": template, "true": true, "foils": foils}, cat, self.idx)

    def test_good_appearance_item_passes(self):
        it, why = self.check("appearance", "alpha is the {x} one", "Solid gray coat with blue eyes",
                             ["Orange tabby with a white chest", "Black cat with a torn ear",
                              "Tiny calico with a pink nose"])
        self.assertIsNone(why)
        self.assertEqual(it["true"], "alpha is the solid gray coat with blue eyes one")
        self.assertEqual(len(it["foils"]), 3)
        self.assertEqual(it["split"], "facts")

    def test_name_may_be_possessive_but_must_be_present(self):
        _, why = self.check("appearance", "alpha's coat is {x}", "solid gray coat with blue eyes",
                            ["orange tabby with a white chest", "black cat with a torn ear", "tiny calico with a pink nose"])
        self.assertIsNone(why)
        _, why = self.check("appearance", "the cat is {x}", "solid gray coat with blue eyes",
                            ["orange tabby with a white chest", "black cat with a torn ear", "tiny calico with a pink nose"])
        self.assertEqual(why, "template lacks the cat name")

    def test_slot_must_appear_exactly_once(self):
        _, why = self.check("appearance", "alpha {x} is {x}", "solid gray coat with blue eyes",
                            ["orange tabby with a white chest", "black cat with a torn ear", "tiny calico with a pink nose"])
        self.assertEqual(why, "template slot not exactly once")

    def test_true_must_be_in_the_cats_own_facts(self):
        _, why = self.check("appearance", "alpha is {x}", "orange tabby with a white chest",
                            ["black cat with a torn ear", "tiny calico with a pink nose", "solid gray coat with blue eyes"])
        self.assertEqual(why, "true not in the cat's own facts")

    def test_foils_must_be_values_of_other_cats(self):
        _, why = self.check("appearance", "alpha is {x}", "solid gray coat with blue eyes",
                            ["orange tabby with a white chest", "black cat with a torn ear", "calico with a green tail"])
        self.assertEqual(why, "foil not in another cat's facts")

    def test_fillers_must_be_distinct(self):
        _, why = self.check("appearance", "alpha is {x}", "solid gray coat with blue eyes",
                            ["orange tabby with a white chest", "orange tabby with a white chest", "tiny calico with a pink nose"])
        self.assertEqual(why, "fillers not distinct")

    def test_split_field_foils_must_be_values_of_other_cats(self):
        _, why = self.check("nicknames", "alpha also goes by {x}", "Al", ["Bee", "Gam", "Nobody"])
        self.assertEqual(why, "foil not a value of another cat")
        it, why = self.check("nicknames", "alpha also goes by {x}", "Al", ["Bee", "Gam", "Bee"])
        self.assertEqual(why, "fillers not distinct")

    def test_true_may_not_appear_in_a_lookalikes_facts(self):
        # alpha's lookalikes are beta and gamma. beta's own appearance also states alpha's coat, so the fact is not unique to alpha.
        records = dict(RECORDS)
        records["beta"] = record("Dining hall dock", {"Physical Description":
                                                      "Orange tabby with a white chest. Solid gray coat with blue eyes too."})
        idx = build.Index(records)
        _, why = build.check_item({"field": "appearance", "template": "alpha is the {x} one",
                                   "true": "Solid gray coat with blue eyes",
                                   "foils": ["Orange tabby with a white chest", "Black cat with a torn ear",
                                             "Tiny calico with a pink nose"]}, "alpha", idx)
        self.assertEqual(why, "true also in a lookalike's facts")

    def test_name_fields_true_must_be_a_cat(self):
        records = dict(RECORDS)
        records["alpha"] = record("Library steps", {"Tell apart from": "Pennywise is a gray cat with a pointed ear.",
                                                    "Physical Description": "Solid gray coat with blue eyes."})
        idx = build.Index(records)
        _, why = build.check_item({"field": "lookalike", "template": "alpha gets mixed up with {x}",
                                   "true": "Pennywise", "foils": ["beta", "gamma", "delta"]}, "alpha", idx)
        self.assertEqual(why, "true is not a cat name")

    def test_template_may_not_repeat_the_filler(self):
        _, why = self.check("appearance", "alpha is the gray coat one {x}", "gray",
                            ["orange tabby with a white chest", "black cat with a torn ear", "tiny calico with a pink nose"])
        self.assertEqual(why, "filler repeated in template")


class ParsingAndCache(unittest.TestCase):
    def test_items_and_verdicts_parse_inside_fences(self):
        text = "```json\n" + json.dumps({"items": [{"field": "food", "template": "alpha eats {x}"}]}) + "\n```"
        self.assertEqual(build.parse_items(text), [{"field": "food", "template": "alpha eats {x}"}])
        verdicts = build.parse_verdicts('{"items": [{"n": 1, "true_supported": true, "foils_false": [true, false, true]}, '
                                        '{"n": 2, "true_supported": true, "foils_false": [true]}]}')
        self.assertEqual(verdicts, {1: {"true_supported": True, "foils_false": [True, False, True]}})

    def test_cached_response_is_reused_without_a_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.gen.json"
            import hashlib
            sha = hashlib.sha256("\n".join(["m", "s", "u"]).encode("utf-8")).hexdigest()
            path.write_text(json.dumps({"sha": sha, "model": "m", "text": "hello", "usage": {"cost": 0.0}}), encoding="utf-8")
            text, _ = build.cached(path, "m", "s", "u", 10, None)
            self.assertEqual(text, "hello")
            with self.assertRaises(RuntimeError):  # changed prompt and no key: nothing is sent
                build.cached(path, "m", "s", "changed", 10, None)

    def test_no_fact_leaks_disputed_or_jokes_into_the_prompt(self):
        idx = build.Index({**RECORDS, "alpha": {**RECORDS["alpha"], "sheet": {
            **RECORDS["alpha"]["sheet"], "Members disagree on": "Some say he is fat.",
            "Running jokes (not facts)": "built like a fridge"}}})
        prompt = build.gen_user_prompt(idx, "alpha")
        self.assertIn("Some say he is fat.", prompt)  # shown only under DISPUTED
        self.assertNotIn("built like a fridge", prompt)


class ScorerTests(unittest.TestCase):
    def test_neutral_replaces_the_name_only(self):
        self.assertEqual(evalc.neutral("alpha's coat is orange, alpha is big", "alpha"),
                         "that cat's coat is orange, that cat is big")
        self.assertEqual(evalc.neutral("alphabet is here", "alpha"), "alphabet is here")

    def test_credit_on_ties_and_margin(self):
        tie = evalc.credit_and_margin([1.0, 1.0, 0.5, 0.2])
        self.assertAlmostEqual(tie["credit"], 0.5)
        self.assertTrue(tie["tie"])
        self.assertFalse(tie["strict"])
        win = evalc.credit_and_margin([2.0, 1.0, 0.5, 0.2])
        self.assertEqual(win["credit"], 1.0)
        self.assertAlmostEqual(win["margin"], 1.0)
        self.assertTrue(win["strict"])

    def test_evaluate_corrected_is_raw_minus_neutral(self):
        items = [item("alpha", "appearance", "alpha is the {x} one", "solid gray coat",
                      ["orange tabby", "black cat", "calico"]),
                 item("beta", "food", "beta eats {x}", "dry food", ["tuna", "fish", "chicken"])]
        with tempfile.TemporaryDirectory() as tmp:
            quiz = Path(tmp) / "cat_facts_quiz.jsonl"
            quiz.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
            model, tok = FakeLM(), FakeTokenizer()
            res = evalc.evaluate(model, tok, tmp, torch.device("cpu"), limit=0, seed=1771)
        self.assertEqual(res["items"], 2)
        self.assertEqual(res["cats"], 2)
        first = res["per_item"][0]
        raw = evalq.item_scores(model, tok, items[0], torch.device("cpu"), model.cfg.max_length)
        base = evalq.item_scores(model, tok, evalc.neutral_item(items[0]), torch.device("cpu"), model.cfg.max_length)
        self.assertAlmostEqual(first["corrected_margin"],
                               (raw[0] - base[0]) - max(r - b for r, b in zip(raw[1:], base[1:])), places=4)
        self.assertIn("accuracy_95_cats", res["raw"])
        self.assertEqual(set(res["per_field"]), {"appearance", "food"})

    def test_intervals_are_reproducible_and_verdicts_follow_whole_cats(self):
        rows_a = [{"cat": c, "field": "food", "raw": 1.0, "raw_strict": True, "corrected": 1.0,
                   "corrected_strict": True, "raw_margin": 1.0, "corrected_margin": 1.0} for c in "abc"]
        rows_b = [{**r, "raw": 0.0, "raw_strict": False, "corrected": 0.0, "corrected_strict": False,
                   "raw_margin": -1.0, "corrected_margin": -1.0} for r in rows_a]
        pair = evalc.compare("A", rows_a, "B", rows_b, "raw")
        self.assertEqual(pair["verdict"], "A better")
        self.assertEqual(pair["only_A_right"], 3)
        again = evalc.compare("A", rows_a, "B", rows_b, "raw")
        self.assertEqual(pair["interval_95_items"], again["interval_95_items"])
        self.assertEqual(evalc.compare("A", rows_a, "A", rows_a, "raw")["verdict"], "cannot tell")


if __name__ == "__main__":
    unittest.main()
