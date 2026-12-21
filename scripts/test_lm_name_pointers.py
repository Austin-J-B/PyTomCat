"""Name pointers (lm_name_pointers.py) and the trainer's <name_other> mask. Every name here is made up."""
import collections
import json
import tempfile
import unittest
from pathlib import Path

import lm_name_pointers as np_
import lm_train

DATA = {"authors": {"111": {"words": {"zorvan": False, "brightwell": False, "mivvy": True}, "display": "Zorvan"},
                    "222": {"words": {"tolliver": False}, "display": "Tolliver"},
                    "333": {"words": {"tolliver": False}, "display": "tolliver2"}},
        "other": {"quellan": False}}


class RewriteTest(unittest.TestCase):
    def setUp(self):
        self.p = np_.Pointers(DATA)

    def rw(self, text, holders=None, mentions=None, stats=None):
        return self.p.rewrite(text, holders or {}, mentions, stats)

    def test_mentions_resolve_by_id(self):
        stats = collections.Counter()
        self.assertEqual(self.rw("@user hi", {"111": 3}, ["111"], stats), "<name_3> hi")
        self.assertEqual(self.rw("@user hi", {"111": 3}, ["999"], stats), "<name_other> hi")
        self.assertEqual(self.rw("ping @user", {}, [None], stats), "ping @user")  # a role mention stays
        self.assertEqual(stats["mentions_to_slot"], 1)
        self.assertEqual(stats["mentions_to_other"], 1)
        self.assertEqual(stats["role_mentions_kept"], 1)

    def test_mention_count_mismatch_leaves_placeholders(self):
        stats = collections.Counter()
        self.assertEqual(self.rw("@user and @user", {"111": 3}, ["111"], stats), "@user and @user")
        self.assertEqual(stats["mention_count_mismatch"], 1)

    def test_typed_names(self):
        self.assertEqual(self.rw("zorvan said hi", {"111": 3}), "<name_3> said hi")
        self.assertEqual(self.rw("zorvan said hi", {"222": 3}), "<name_other> said hi")
        self.assertEqual(self.rw("ask quellan", {"111": 1}), "ask <name_other>")  # lexicon-only name
        self.assertEqual(self.rw("zorvan's cat", {"111": 2}), "<name_2>'s cat")
        self.assertEqual(self.rw("ZORVAN!!", {"111": 2}), "<name_2>!!")
        self.assertEqual(self.rw("zorvan brightwell is here", {"111": 2}), "<name_2> is here")
        self.assertEqual(self.rw("thanks @zorvan", {"111": 2}), "thanks <name_2>")  # no ping

    def test_ambiguous_names_need_a_cue(self):
        holders = {"111": 4}
        self.assertEqual(self.rw("a mivvy thing", holders), "a mivvy thing")
        self.assertEqual(self.rw("Mivvy is it", holders), "Mivvy is it")  # sentence start
        self.assertEqual(self.rw("ok so Mivvy did", holders), "ok so <name_4> did")
        self.assertEqual(self.rw("hi mivvy", holders), "hi <name_4>")
        self.assertEqual(self.rw("@mivvy look", holders), "<name_4> look")
        self.assertEqual(self.rw("lol. Mivvy did", holders), "lol. Mivvy did")

    def test_protected_text(self):
        holders = {"111": 1}
        self.assertEqual(self.rw(":zorvan: <url> #channel", holders), ":zorvan: <url> #channel")
        self.assertEqual(self.rw("<name_2> zorvan", holders), "<name_2> <name_1>")
        self.assertEqual(self.rw("zorvanic", holders), "zorvanic")

    def test_two_holders_with_one_name_is_other(self):
        self.assertEqual(self.rw("tolliver?", {"222": 1, "333": 2}), "<name_other>?")
        self.assertEqual(self.rw("tolliver?", {"222": 1}), "<name_1>?")

    def test_fill(self):
        self.assertEqual(np_.fill("<name_2> lol <name_other>", {2: "Zed"}), "Zed lol someone")
        self.assertEqual(np_.fill("hey <name_5>", {}), "hey someone")

    def test_reply_pointers(self):
        pt, holders = np_.reply_pointers({1: "Zorvan", 2: "Glimmerfax"}, DATA)
        self.assertEqual(pt.rewrite("zorvan and Glimmerfax, ask quellan", holders),
                         "<name_1> and <name_2>, ask <name_other>")
        self.assertEqual(pt.rewrite("a glimmerfax thing", holders), "a glimmerfax thing")  # new word: needs a cue
        self.assertEqual(pt.rewrite("tolliver?", holders), "<name_other>?")  # known person, not speaking
        pt, holders = np_.reply_pointers({3: "Tolly"}, DATA, slot_ids={3: "222"})
        self.assertEqual(pt.rewrite("tolliver?", holders), "<name_3>?")  # known words through the author ID
        pt, holders = np_.reply_pointers({1: "Bramblecat"}, {"authors": {}, "other": {}}, cats={"bramblecat"})
        self.assertEqual(pt.rewrite("hi bramblecat", holders), "hi bramblecat")  # cat names never count

    def test_name_words(self):
        self.assertTrue({"zorvan", "great", "zorvanthegreat"} <= np_.name_words("ZorvanTheGreat#1234"))
        self.assertNotIn("zo", np_.name_words("Zo Q"))


class CorpusTest(unittest.TestCase):
    def test_rewrite_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            export, src = tmp / "export", tmp / "src"
            export.mkdir()
            src.mkdir()
            msgs = [{"id": "1", "author_id": "111", "content": "hello"},
                    {"id": "2", "author_id": "222", "content": "<@111> zorvan hi"},
                    {"id": "3", "author_id": "333", "content": "tolliver?"},  # takes slot 2 from 222 (lru)
                    {"id": "4", "author_id": "111", "content": "<@&5> tolliver"}]
            (export / "c.jsonl").write_text("".join(json.dumps(m) + "\n" for m in msgs), encoding="utf-8")
            session = {"id": "s1", "split": "train", "channel": "c", "msgs": [
                {"s": 1, "source_id": "1", "text": "hello"},
                {"s": 2, "source_id": "2", "text": "@user zorvan hi"},
                {"s": 2, "source_id": "3", "text": "tolliver?", "quote": "zorvan hi"},
                {"s": 1, "source_id": "4", "text": "@user tolliver"}]}
            (src / "sessions.jsonl").write_text(json.dumps(session) + "\n", encoding="utf-8")
            (src / "cat_lines_train.jsonl").write_text(json.dumps({"text": "zorvan fed the cat"}) + "\n",
                                                       encoding="utf-8")
            (src / "build_manifest.json").write_text("{}", encoding="utf-8")
            stats = np_.rewrite_corpus(src, tmp / "dst", DATA, export)
            out = json.loads((tmp / "dst" / "sessions.jsonl").read_text(encoding="utf-8"))
            texts = [m["text"] for m in out["msgs"]]
            # "@zorvan zorvan hi": the mention and the typed name are one pointer after the collapse
            self.assertEqual(texts, ["hello", "<name_1> hi", "<name_2>?", "@user <name_2>"])
            self.assertEqual(out["msgs"][2]["quote"], "<name_1> hi")
            cat = json.loads((tmp / "dst" / "cat_lines_train.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(cat["text"], "<name_other> fed the cat")
            manifest = json.loads((tmp / "dst" / "build_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("name_pointers", manifest)
            self.assertEqual(stats["messages"], 4)
            with self.assertRaises(SystemExit):
                np_.rewrite_corpus(src, tmp / "dst", DATA, export)  # never overwrites


class TrainerMaskTest(unittest.TestCase):
    class Tok:
        def __init__(self, names):
            self.id = {"<name_other>": 5, "<name_1>": 6}
            self.names = names

    def test_name_other_is_never_a_target(self):
        rows = [[1, 5, 2, 6, 5], [1, 2]]
        self.assertEqual(lm_train.training_ignore(rows, self.Tok(True), []), [{1, 4}, set()])
        self.assertIsNone(lm_train.training_ignore(rows, self.Tok(False), []))


if __name__ == "__main__":
    unittest.main()
