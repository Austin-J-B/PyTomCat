"""Exercise benchmark scoring with a temporary vote database and real checkpoints."""
from contextlib import closing, redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

import lm_ab_review as review
import lm_judge_benchmark as benchmark
import lm_judge_benchmark_eval as evaluate
import lm_refine_pairs as human


class BenchmarkEvaluationTest(unittest.TestCase):
    def test_scores_reserved_vote_without_touching_real_database(self):
        pool=json.loads(benchmark.OUTPUT.read_text(encoding="utf8"))["prompts"]
        card=pool[0]; source=human.ab_sources()[card["id"]]
        with tempfile.TemporaryDirectory() as tmp:
            private=Path(tmp); directory=private/"ab_review"; directory.mkdir()
            fake_pool=directory/"deep10_pool_benchmark.json"
            fake_pool.write_text(json.dumps({"prompts":[card]}),encoding="utf8")
            reviewer=review.Review(directory)
            with closing(reviewer._connect()) as db,db:
                db.execute("INSERT INTO cards (prompt,message,a,b,a_features,b_features,choice) VALUES (?,?,?,?,?,?,?)",
                           (card["id"],card["message"],card["options"][0]["text"],card["options"][1]["text"],
                            json.dumps(card["options"][0]["features"]),json.dumps(card["options"][1]["features"]),"a"))
            out=private/"output"; out.mkdir()
            with (mock.patch.object(evaluate.data.corpus,"PRIVATE",private),
                  mock.patch.object(evaluate.human,"ab_sources",return_value={card["id"]:source}),
                  mock.patch.object(evaluate.benchmark,"ROOT",out),
                  mock.patch.object(evaluate.benchmark,"OUTPUT",fake_pool),redirect_stdout(io.StringIO())):
                evaluate.main()
            result=json.loads((out/"evaluation.json").read_text(encoding="utf8"))
            self.assertEqual(result["rated_cards"],1)
            self.assertEqual(result["models"]["three_ranking"]["all"]["preference_pairs"],1)


if __name__=="__main__": unittest.main()
