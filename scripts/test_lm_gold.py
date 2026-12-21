"""Checks for the gold-label grading set (lm_gold_prepare.py) and its LAN grading server.

CPU only, synthetic data only (no private corpus needed). The server tests are skipped when
cache/tomcat_lm/gold_review/gold_server.py is absent (it lives in the gitignored cache).

    CUDA_VISIBLE_DEVICES= .venv/Scripts/python.exe -m unittest scripts/test_lm_gold.py
"""
import hashlib
import importlib.util
import json
import os
import random
import socket
import sqlite3
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import closing
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_gold_prepare as gp

SERVER = Path(__file__).resolve().parents[1] / "cache" / "tomcat_lm" / "gold_review" / "gold_server.py"


def rows(n=400):
    return [{"session_id": f"sess{i // 7}", "split": "quiz", "reply_index": 3 + i % 7, "target_index": 1 + i % 7,
             "reply_source_id": str(1000 + i), "target_source_id": str(5000 + i)} for i in range(n)]


def item(k, channel="general", question=False, session=None, day=None):
    return {"id": f"s{k}:4", "session_id": session or f"s{k}", "channel": channel, "day": day or f"2026-01-{k % 28 + 1:02d}",
            "year": 2026, "context": [{"s": 1, "text": f"is this message {k}?" if question else f"message {k}"}],
            "parent": 0, "speaker": 2, "re": 1, "real": f"reply {k}", "reply_source_id": str(k),
            "target_source_id": str(k + 1), "is_question": question}


def built(k, n_cands=3):
    it = item(k)
    return {**it, "locked_eval": k % 3 == 0, "candidates": [
        {"text": f"cand {k}.{c}", "roles": ["real"] if c == 0 else ["random"], "meta": {"seed": c}}
        for c in range(n_cands)]}


class SelectionRule(unittest.TestCase):
    def test_gold_rule_matches_the_shared_definition(self):
        data = rows()
        gold = gp.gold_rows(data)
        expect = [r for r in data
                  if int(hashlib.sha256(f"{r['session_id']}:{r['reply_index']}".encode()).hexdigest(), 16) % 10 == 0]
        self.assertEqual(gold, expect)
        self.assertTrue(0 < len(gold) < len(data))
        self.assertTrue(all(gp.is_gold(gp.row_id(r)) for r in gold))

    def test_selection_is_deterministic_and_order_free(self):
        pool = [item(k, channel=f"c{k % 4}", question=k % 3 == 0, session=f"s{k // 2}") for k in range(120)]
        first = [it["id"] for it in gp.select(pool, 40)]
        shuffled = list(pool)
        random.Random(5).shuffle(shuffled)
        self.assertEqual(first, [it["id"] for it in gp.select(shuffled, 40)])
        self.assertEqual(len(set(first)), 40)

    def test_selection_spreads_and_hits_question_share(self):
        pool = [item(k, channel="big" if k % 5 else "small", question=k % 3 == 0) for k in range(200)]
        picked = gp.select(pool, 50)
        self.assertEqual(sum(it["is_question"] for it in picked), round(50 * gp.QUESTION_SHARE))
        self.assertEqual(len({it["session_id"] for it in picked}), 50)
        self.assertGreaterEqual(sum(it["channel"] == "small" for it in picked), 20)

    def test_locked_share_is_exact_and_stable(self):
        ids = [f"x{k}:1" for k in range(100)]
        locked = gp.mark_locked(ids)
        self.assertEqual(len(locked), 30)
        self.assertEqual(locked, gp.mark_locked(list(reversed(ids))))

    def test_repetition_loop_keeps_member_style(self):
        self.assertFalse(gp.repetition_loop("LMFAOOOOOOOOOOO"))
        self.assertFalse(gp.repetition_loop("no no no"))
        self.assertTrue(gp.repetition_loop("one, one, one, one of them"))

    def test_rerank_takes_best_per_bucket_then_fills(self):
        samples = [{"text": t, "scores": {"rerank": s}} for t, s in
                   [("ok", -1.0), ("yes", -0.5), ("that is so true", -2.0), ("a b c d e f g", -3.0), ("lol", -0.1)]]
        self.assertEqual(gp.rerank(samples), [4, 2, 3])


class DatabaseIdempotence(unittest.TestCase):
    def test_rerun_keeps_grades_and_only_adds(self):
        with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(Path(tmp) / "db.sqlite3")) as conn:
            self.assertEqual(gp.store(conn, [built(1), built(2)]), 2)
            cid = conn.execute("SELECT candidate_id FROM candidates ORDER BY candidate_id LIMIT 1").fetchone()[0]
            with conn:
                conn.execute("INSERT INTO grades (candidate_id, grade, created_at) VALUES (?, 'good', 'now')", (cid,))
            before = conn.execute("SELECT * FROM candidates ORDER BY candidate_id").fetchall()
            changed = built(1, n_cands=5)  # a rebuilt version of an existing prompt must not replace it
            self.assertEqual(gp.store(conn, [changed, built(2), built(3)]), 1)
            self.assertEqual(conn.execute("SELECT candidate_id, grade FROM grades").fetchall(), [(cid, "good")])
            after = conn.execute("SELECT * FROM candidates ORDER BY candidate_id").fetchall()
            self.assertEqual(after[:len(before)], before)
            self.assertEqual([r[0] for r in conn.execute("SELECT prompt_id FROM prompts ORDER BY position")],
                             ["s1:4", "s2:4", "s3:4"])
            self.assertEqual(gp.store(conn, [built(1), built(2), built(3)]), 0)

    def test_refuses_to_grow_past_count(self):
        self.assertIsNone(gp.check_room(0, 100, 100))   # first build
        self.assertIsNone(gp.check_room(100, 0, 100))   # rerun, nothing new
        self.assertIsNone(gp.check_room(100, 0, 99))    # a lower --count is a no-op, not a refusal
        self.assertIsNone(gp.check_room(100, 20, 120))  # a raised --count adds
        self.assertIn("refusing", gp.check_room(100, 1, 100))


def free_port():
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(SERVER.is_file(), "grading server lives in the gitignored cache")
class GradeApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("gold_server_under_test", SERVER)
        cls.gs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.gs)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "labels.sqlite3"
        with closing(sqlite3.connect(self.db)) as conn:
            gp.store(conn, [built(1), built(2)])
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()
        self.tmp.cleanup()

    def serve(self, lan="127.0.0.0/8"):
        port = free_port()
        server = self.gs.make_server("127.0.0.1", port, lan, self.db)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.servers.append(server)
        return f"http://127.0.0.1:{port}"

    def call(self, url, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read() or b"null") if "json" in r.headers["Content-Type"] else r.read()
        except urllib.error.HTTPError as e:
            body = e.read()
            return e.code, json.loads(body or b"null") if "json" in (e.headers["Content-Type"] or "") else body

    def test_no_torch_at_serve_time(self):
        self.assertNotIn("torch", sys.modules)

    def test_grade_round_trip_change_and_export(self):
        base = self.serve()
        status, page = self.call(base + "/")
        self.assertEqual(status, 200)
        status, prompt = self.call(base + "/api/prompt?i=0")
        self.assertEqual(status, 200)
        self.assertNotIn("source", json.dumps(prompt))
        self.assertNotIn("seed", json.dumps(prompt))
        cid = prompt["candidates"][0]["id"]
        self.assertEqual(self.call(base + "/api/grade", {"candidate_id": cid, "grade": "good"})[0], 200)
        status, result = self.call(base + "/api/grade", {"candidate_id": cid, "grade": "meh"})
        self.assertEqual((status, result["progress"]["graded"]), (200, 1))
        _, prompt = self.call(base + "/api/prompt?i=0")
        self.assertEqual(prompt["candidates"][0]["grade"], "meh")
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual([g for (g,) in conn.execute("SELECT grade FROM grades ORDER BY grade_id")], ["good", "meh"])
        self.assertEqual(self.call(base + "/api/note", {"prompt_id": prompt["prompt_id"], "note": "hm"})[0], 200)
        status, out = self.call(base + "/api/export", {})
        self.assertEqual((status, out["rows"]), (200, 1))
        row = json.loads((Path(self.tmp.name) / "export.jsonl").read_text(encoding="utf-8"))
        self.assertEqual((row["grade"], row["times_graded"], row["note"]), ("meh", 2, "hm"))
        self.assertIn("source", row)

    def test_rejects_bad_input_and_foreign_requests(self):
        base = self.serve()
        cid = self.call(base + "/api/prompt?i=0")[1]["candidates"][0]["id"]
        self.assertEqual(self.call(base + "/api/grade", {"candidate_id": cid, "grade": "great"})[0], 400)
        self.assertEqual(self.call(base + "/api/grade", {"candidate_id": 10 ** 6, "grade": "good"})[0], 400)
        self.assertEqual(self.call(base + "/api/grade", {"candidate_id": cid, "grade": "good"},
                                   {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.call(base + "/api/prompt?i=99")[0], 400)
        outside = self.serve(lan="10.0.0.0/8")
        self.assertEqual(self.call(outside + "/api/state")[0], 403)
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM grades").fetchone()[0], 0)

    def test_resume_points_at_first_ungraded_prompt(self):
        base = self.serve()
        prompt = self.call(base + "/api/prompt?i=0")[1]
        for c in prompt["candidates"]:
            self.call(base + "/api/grade", {"candidate_id": c["id"], "grade": "bad"})
        state = self.call(base + "/api/state")[1]
        self.assertEqual((state["prompts_done"], state["first_ungraded"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
