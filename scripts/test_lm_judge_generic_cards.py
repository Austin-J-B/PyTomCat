"""Regression tests for judge-only generic-answer review cards."""
import random
import json
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

import lm_ab_review as review
import lm_refine_pairs as pairs
from lm_human_context_judge import ranking_adjustment


class GenericCardsTest(unittest.TestCase):
    def test_fixed_pair_keeps_generic_reply_on_open_question(self):
        prompt = {"fixed_pair": True, "message": "Where is the cat?", "options": [
            {"text": "idk", "features": [0., 0., 0.]},
            {"text": "near the campus library", "features": [0., 0., 0.]},
        ]}
        result = review.pair_for_prompt(prompt, review.PRIOR, 0, random.Random(3))
        self.assertEqual({row["text"] for row in result}, {"idk", "near the campus library"})

    def test_generic_cards_do_not_become_generator_training_pairs(self):
        item = {"id": "probe", "parent": 0, "context": [{"text": "Where is the cat?"}]}
        sources = {"probe": [(item, {"idk": ["idk"], "near library": ["near", "library"]},
                              "ab_judge_generic_20261118")]}
        vote = {"prompt": "probe", "message": "Where is the cat?", "a": "idk",
                "b": "near library", "choice": "b"}
        self.assertIsNone(pairs.explicit_pair(vote, sources, set(), None))

    def test_benchmark_cards_do_not_become_generator_training_pairs(self):
        item = {"id": "probe", "benchmark_holdout": True, "parent": 0,
                "context": [{"text": "Where is the cat?"}]}
        sources = {"probe": [(item, {"idk": ["idk"], "near library": ["near", "library"]},
                              "ab_judge_benchmark_test")]}
        vote = {"prompt": "probe", "message": "Where is the cat?", "a": "idk",
                "b": "near library", "choice": "b"}
        self.assertIsNone(pairs.explicit_pair(vote, sources, set(), None))

    def test_benchmark_votes_are_excluded_from_ranker_updates(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); directory=root/"ab_review"; directory.mkdir()
            source=root/"selftrain"/"ab_judge_benchmark_test"; source.mkdir(parents=True)
            (source/"prompts.jsonl").write_text(json.dumps({"id":"reserved","benchmark_holdout":True})+"\n",encoding="utf8")
            reviewer=review.Review(directory)
            with closing(reviewer._connect()) as db, db:
                for pid in ("normal","reserved"):
                    db.execute("INSERT INTO cards (prompt,message,a,b,a_features,b_features,choice) VALUES (?,?,?,?,?,?,?)",
                               (pid,"where is the cat?","a","b","[0,0,0]","[1,1,1]","b"))
            result=review.preference_snapshot(directory/"votes.sqlite3")
            self.assertEqual(result["decisive"],1)

    def test_penalty_is_small_specific_and_optional(self):
        for text in ("idk", "I don't know.", "I'm not sure", "no idea!"):
            self.assertEqual(ranking_adjustment(text), -0.2)
        for text in ("I don't know, but I can check", "maybe near the library", "yes", "no"):
            self.assertEqual(ranking_adjustment(text), 0.)
        self.assertEqual(ranking_adjustment("idk", 0), 0.)

    def test_retired_pending_card_is_parked_without_deleting_it(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prompt = {"id": "probe", "fixed_pair": True, "message": "Where is the cat?", "options": [
                {"text": "idk", "features": [0., 0., 0.]},
                {"text": "near the campus library", "features": [0., 0., 0.]},
            ]}
            (root / "pool.json").write_text(json.dumps({"prompts": []}), encoding="utf8")
            pool = root / "deep10_pool_judge_generic.json"
            pool.write_text(json.dumps({"prompts": [prompt]}), encoding="utf8")
            reviewer = review.Review(root)
            self.assertEqual(reviewer.advance({})["status"], "ready")
            pool.rename(root / "archived_judge_generic.json")
            self.assertEqual(reviewer.advance({})["status"], "complete")
            with closing(sqlite3.connect(root / "votes.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT prompt,choice FROM cards").fetchall(), [("probe", None)])


if __name__ == "__main__":
    unittest.main()
