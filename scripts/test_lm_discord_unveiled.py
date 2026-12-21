"""Tests for lm_discord_unveiled (made-up servers and messages only)."""
import gzip
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import lm_discord_unveiled as du

try:
    import zstandard
except ImportError:  # the CI test venv may not have it
    zstandard = None


def msg(i, text, bot=False, kind=0, ref=None):
    return {"id": str(i), "type": kind, "content": text, "timestamp": "2023-01-01T00:00:00+00:00",
            "channel_id": "5", "is_bot": bot, "author": {"id": "a1", "username": "zorvan", "bot": bot},
            "mentions": [{"id": "a2"}], "message_reference": {"message_id": str(ref)} if ref else None}


class PickTest(unittest.TestCase):
    def test_pick_rules(self):
        servers = [
            {"id": "100000000000000001", "preferred_locale": "en-US", "name": "Cozy Cats", "keywords": ["chill"]},
            {"id": "100000000000000002", "preferred_locale": "fr", "name": "Chats", "keywords": []},
            {"id": "100000000000000003", "preferred_locale": "en-US", "name": "Moon Crypto", "keywords": []},
            {"id": "100000000000000004", "preferred_locale": "en-GB", "name": "Town", "keywords": ["roleplay"]},
            {"id": "100000000000000005", "preferred_locale": "en-US", "name": "Hangout", "description": "18+ only"},
        ]
        with tempfile.TemporaryDirectory() as d:
            meta, out = Path(d) / "m.txt", Path(d) / "sel.json"
            meta.write_text(json.dumps(servers), encoding="utf-8")
            report = du.pick(meta, out)
            self.assertEqual(json.loads(out.read_text())["guilds"], ["100000000000000001"])
            self.assertEqual(report["excluded_topic"], 3)


class CompactTest(unittest.TestCase):
    def test_compact(self):
        row = du.compact(msg(7, "hi there", ref=3))
        self.assertEqual((row["x"], row["r"], row["m"], row["a"]), ("hi there", "3", ["a2"], "a1"))
        self.assertIsNone(du.compact(msg(8, "beep", bot=True)))
        self.assertIsNone(du.compact(msg(9, "joined", kind=7)))
        self.assertIsNone(du.compact(msg(10, "   ")))
        self.assertEqual(len(du.compact(msg(11, "x" * 9000))["x"]), du.MAX_TEXT)


@unittest.skipIf(zstandard is None, "zstandard not installed")
class ExtractTest(unittest.TestCase):
    def build(self, d, members):
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w") as tf:
            for name, data in members:
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        path = Path(d) / "a.zst"
        path.write_bytes(zstandard.ZstdCompressor().compress(raw.getvalue()))
        return path

    def test_stream_picks_caps_and_ignores_paths(self):
        keep, skip = "100000000000000001", "100000000000000002"
        lines = lambda n: "".join(json.dumps(msg(i, f"msg {i}")) + "\n" for i in range(n)).encode()
        with tempfile.TemporaryDirectory() as d:
            sel = Path(d) / "sel.json"
            sel.write_text(json.dumps({"guilds": [keep, "100000000000000003"]}))
            archive = self.build(d, [
                (f"./{keep}.json", lines(50) + b"not json\n" + json.dumps(msg(99, "b", bot=True)).encode() + b"\n"),
                (f"./{skip}.json", lines(5)),
                ("../../100000000000000003.json", lines(3)),  # traversal-looking name: only the id is used
            ])
            out = Path(d) / "out"
            stats = du.extract(archive, out, sel, max_guild_read=10 ** 9)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             [f"{keep}.jsonl.gz", "100000000000000003.jsonl.gz"])
            rows = [json.loads(l) for l in gzip.open(out / f"{keep}.jsonl.gz", "rt")]
            self.assertEqual(len(rows), 50)
            self.assertEqual((stats["bad_lines"], stats["dropped_bot_or_system_or_empty"]), (1, 1))
            self.assertFalse((Path(d).parent / "100000000000000003.json").exists())
            # Rerun skips finished servers; a tight per-server cap stops early.
            again = du.extract(archive, out, sel)
            self.assertEqual(again["skipped_already_done"], 2)
            for p in out.iterdir():
                p.unlink()
            capped = du.extract(archive, out, sel, max_guild_read=500)
            self.assertGreaterEqual(capped["guilds_capped"], 1)


def converter():
    try:
        return du.Converter(set(), {"quellan": False})
    except FileNotFoundError:  # private blocklist only exists on the research machine
        return None


def row(i, author, name, text, t, ref=None, mentions=()):
    return {"id": str(i), "t": f"2023-01-01T00:{t:02d}:00+00:00", "c": "5", "a": author, "n": name, "x": text,
            "m": list(mentions), "r": str(ref) if ref else None}


@unittest.skipIf(converter() is None, "private blocklist missing")
class SessionsTest(unittest.TestCase):
    def test_convert(self):
        c, stats = converter(), __import__("collections").Counter()
        rows = [row(1, "a1", "Zorvan", "hey everyone", 0),
                row(2, "a2", "mivvy_2", "hi <@a1> how are you", 1, ref=1, mentions=["a1"]),
                row(3, "a1", "Zorvan", "good, ask quellan about <@a9> later <@&b7c2> <#c3d4>", 2, mentions=["a9"]),
                row(4, "a2", "mivvy_2", "ok so Mivvy will do it https://x.example/y", 3),
                row(5, "a3", "tolliver", "late reply", 59)]  # 56 minutes later: a new session of one message
        sessions = c.convert("100000000000000001", rows, stats)
        self.assertEqual(len(sessions), 1)
        texts = [m["text"] for m in sessions[0]["msgs"]]
        self.assertEqual(texts[1], "hi <name_1> how are you")
        self.assertEqual(texts[2], "good, ask <name_other> about <name_other> later @user #channel")
        self.assertIn("<name_2>", texts[3])
        self.assertIn("<url>", texts[3])
        self.assertEqual(sessions[0]["msgs"][1]["re"], 1)
        self.assertNotIn("zorvan", json.dumps(sessions).lower())
        self.assertNotIn("a1", json.dumps(sessions))
        self.assertEqual(stats["sessions_too_short"], 1)

    def test_privacy_scrub(self):
        c, stats = converter(), __import__("collections").Counter()
        rows = [row(1, "a1", "x1", "join discord.gg/abc123 or www.example.com/page", 0),
                row(2, "a2", "x2", "my ip is 10.0.0.12:25565 and call 555 123 4567 or 12345678901", 1),
                row(3, "a1", "x1", "send to 0x52908400098527886E0F7030069857D2E4169EE7 lol", 2),
                row(4, "a2", "x2", "follow @some_handle and ping @everyone, @user", 3)]
        texts = [m["text"] for m in c.convert("100000000000000001", rows, stats)[0]["msgs"]]
        self.assertEqual(texts[0], "join <url> or <url>")
        self.assertEqual(texts[1], "my ip is and call or")
        self.assertEqual(texts[2], "send to lol")
        self.assertEqual(texts[3], "follow <name_other> and ping @everyone, @user")

    def test_ccc_overlap_drops_server(self):
        long = "this is a long message that we wrote on our own server once"
        c = du.Converter({du._norm(long + str(i)) for i in range(3)}, {})
        stats = __import__("collections").Counter()
        rows = [row(i, "a1", "x", long + str(i), i) for i in range(3)]
        self.assertEqual(c.convert("100000000000000001", rows, stats), [])
        self.assertEqual(stats["servers_dropped_ccc_overlap"], 1)

    def test_common_ccc_phrases_drop_messages_not_server(self):
        long = "this is a long message that we wrote on our own server once"
        ccc = {du._norm(long + str(i)) for i in range(3)}
        try:
            c = du.Converter(ccc, {}, rare=set())  # all three are common phrases: found in many servers
        except FileNotFoundError:
            self.skipTest("private blocklist missing")
        stats = __import__("collections").Counter()
        rows = [row(i, "a1", "x", long + str(i), i) for i in range(3)] + \
               [row(10, "a2", "y", "hello there", 4), row(11, "a1", "x", "hi back", 5)]
        sessions = c.convert("100000000000000001", rows, stats)
        self.assertEqual(stats["servers_dropped_ccc_overlap"], 0)
        self.assertEqual(stats["messages_ccc_match"], 3)
        self.assertEqual([m["text"] for m in sessions[0]["msgs"]], ["hello there", "hi back"])


class HandlesTest(unittest.TestCase):
    def test_local_handles_replaced_shared_kept(self):
        def sess(guild, i, text):
            return {"id": f"unveiled_{guild}_5_{i:012x}", "split": "train", "msgs": [{"s": 1, "text": text}]}
        rows = [sess("11", 1, "ask xXQuorvexXx or dark_quill99 about it"),
                sess("11", 2, "MistyPlume said get a ps5 lol <name_other> <name_1>"),
                sess("22", 3, "my ps5 broke"), sess("33", 4, "ps5 again"), sess("44", 5, "ps5 is fine"),
                sess("55", 6, "ps5 and mp3s")]
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "s.jsonl", Path(d) / "out.jsonl"
            src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            stats = du.scrub_handles(src, dst, workers=2)
            with dst.open(encoding="utf-8") as fh:
                texts = [json.loads(l)["msgs"][0]["text"] for l in fh]
        self.assertEqual(texts[0], "ask <name_other> or <name_other> about it")
        self.assertEqual(texts[1], "<name_other> said get a ps5 lol <name_other> <name_1>")
        self.assertEqual(texts[2], "my ps5 broke")  # ps5 is in 5 servers: shared, kept
        self.assertEqual(stats["handles_replaced"], 3)


if __name__ == "__main__":
    unittest.main()
