"""Focused tests for the lossless paths and intentional emoji folding."""
import collections
import hashlib
import unittest
import json
import tempfile
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

try:
    from scripts import lm_tokenizer as lm
except ImportError:
    import lm_tokenizer as lm

FIXED, SLOTS, SP, YEARS, Tokenizer = lm.FIXED, lm.SLOTS, lm.SP, lm.YEARS, lm.Tokenizer


class TokenizerTests(unittest.TestCase):
    def setUp(self):
        chars = list("abcdefghijklmnopqrstuvwxyz0123456789'-")
        cats = ["eraser", "ford f-150", "mr stinky", "ty", "bdubs", "thefreaker"]
        custom = [{"name": "wheeze", "id": "123", "animated": False},
                  {"name": "dance", "id": "456", "animated": True}]
        england = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
        emoji = ["😭", "❤️", "👍🏽", "👨‍👩‍👧", "🇺🇸", england, "1️⃣", "✨"]
        atomic = FIXED + SLOTS + YEARS + [":wheeze:", ":dance:"] + emoji + ["!", "'"]
        vocab = list(dict.fromkeys(atomic + chars + [SP + c for c in chars]
                                   + cats + [SP + c for c in cats]))
        self.tok = Tokenizer({"vocab": vocab, "atomic": atomic, "merges": [],
                              "protected": cats, "chars": chars, "custom_emoji": custom})

    def test_lossless_text(self):
        for text in ["LMAO Eraser is so fat bro :wheeze: 😭😭 iPhone",
                     "Ford F-150 and Mr Stinky! TY ty BDubs TheFreaker",
                     "space  space \n tab\t and invisible\u200b",
                     "DON'T and O'Brien", "café İ 中文 ✨",
                     "❤️ 👍🏽 👨‍👩‍👧 🇺🇸 1️⃣"]:
            with self.subTest(text=text):
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_cat_names_are_whole(self):
        for text in ["eraser", "Ty", "Mr Stinky", "Ford F-150", "BDubs", "TheFreaker"]:
            with self.subTest(text=text):
                tokens = self.tok.tokens(text)
                self.assertIn(text.lower(), tokens)
                self.assertEqual(self.tok.decode(tokens), text)

    def test_custom_discord_and_foreign(self):
        for text, expected in [(":wheeze:", "<:wheeze:123>"),
                               (":dance:", "<a:dance:456>")]:
            self.assertEqual(self.tok.tokens(text), [text])
            self.assertEqual(self.tok.decode(self.tok.encode(text), discord=True), expected)
        self.assertEqual(self.tok.tokens(":foreign:"), ["<xemoji>"])

    def test_photo_follows_text_and_is_available_to_later_turns(self):
        session = {"year": 2026, "channel": "chat", "cats": ["eraser"], "msgs": [
            {"s": 1, "text": "fat", "photo": ["eraser", "ford f-150"]},
            {"s": 2, "re": 1, "text": "lol", "img": True}]}
        tokens = self.tok.session_tokens(session)
        photo = tokens.index("<photo>")
        self.assertEqual(tokens[photo + 1:photo + 3], [SP + "eraser", SP + "ford f-150"])
        self.assertEqual(self.tok.decode(tokens[tokens.index("<s1>") + 1:photo]), "fat")
        self.assertEqual(tokens[photo + 3], "<eom>")
        self.assertGreater(tokens.index("<s2>"), photo)
        self.assertEqual(tokens[-3:], ["<img>", "<eom>", "<eos>"])

    def test_cat_steering_requires_explicit_known_context(self):
        session = {"year": 2026, "channel": "chat", "cats": ["eraser"],
                   "msgs": [{"s": 1, "text": "hi", "photo": ["eraser"]}]}
        self.assertNotIn("<cats>", self.tok.session_tokens(session))
        steered = self.tok.session_tokens(session, known_cats=["Eraser"])
        self.assertEqual(steered[steered.index("<cats>") + 1], SP + "eraser")
        self.assertNotIn("<cats>", self.tok.session_tokens(session, tags=False, known_cats=["eraser"]))

    def test_emoji_sequences_are_single_units(self):
        for emoji in ["😭", "❤️", "👍🏽", "👨‍👩‍👧", "🇺🇸", "1️⃣"]:
            self.assertEqual(self.tok.tokens(emoji), [emoji])
        england = "\U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"
        self.assertEqual(self.tok.tokens(england + england), [england, england])
        self.assertEqual(self.tok.decode(self.tok.encode(england)), england)
        # One shared rare token intentionally loses the identity of the emoji.
        self.assertEqual(self.tok.tokens("🫠"), ["<emoji_rare>"])

    def test_multi_size_training_matches_individual_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sessions.jsonl").write_text(json.dumps({"split": "train", "channel": "chat",
                "msgs": [{"text": "banana bandana banana bandana " * 30}]}) + "\n", encoding="utf-8")
            (root / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
            (root / "emoji.json").write_text("[]", encoding="utf-8")
            (root / "profiles.json").write_text(json.dumps({"profiles": {"1": {"actual_name": "Eraser"}}}), encoding="utf-8")
            with patch.object(lm, "CORPUS", root), patch.object(lm, "EMOJIS", root / "emoji.json"), \
                    patch.object(lm, "PROFILES", root / "profiles.json"), redirect_stdout(StringIO()):
                lm.train([2, 4, 6])
                for size in (2, 4, 6):
                    individual = root / f"individual_{size}.json"
                    lm.train([size], individual)
                    self.assertEqual(json.loads((root / f"tokenizer_{size}.json").read_text(encoding="utf-8")),
                                     json.loads(individual.read_text(encoding="utf-8")))


def build_tokenizer(root: Path, text: str, custom: list) -> dict:
    """Run the real build (lm.train) on a small training split; returns the saved JSON."""
    (root / "sessions.jsonl").write_text(json.dumps({"split": "train", "channel": "chat",
        "msgs": [{"text": text * 30}]}) + "\n", encoding="utf-8")
    (root / "cat_lines_train.jsonl").write_text("", encoding="utf-8")
    (root / "emoji.json").write_text(json.dumps(custom), encoding="utf-8")
    (root / "profiles.json").write_text(json.dumps({"profiles": {"1": {"actual_name": "Eraser"}}}), encoding="utf-8")
    out = root / "tokenizer_build.json"
    with patch.object(lm, "CORPUS", root), patch.object(lm, "EMOJIS", root / "emoji.json"), \
            patch.object(lm, "PROFILES", root / "profiles.json"), redirect_stdout(StringIO()):
        lm.train([300], out)
    return json.loads(out.read_text(encoding="utf-8"))


class EmoticonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = build_tokenizer(Path(tmp.name), "hello there xd XD o7 :) :D <3 😭 ",
                                    [{"name": "wheeze", "id": "123", "animated": False}])
        self.tok = Tokenizer(self.data)
        # The same tokenizer with the emoticon tokens removed: the behaviour before this change.
        emo = set(lm.EMOTICONS)
        self.legacy = Tokenizer({**self.data, "vocab": [t for t in self.data["vocab"] if t not in emo],
                                 "atomic": [t for t in self.data["atomic"] if t not in emo]})

    def test_build_adds_every_emoticon_as_atomic(self):
        self.assertEqual(self.tok.emoticons, lm.EMOTICONS)
        for e in lm.EMOTICONS:
            self.assertIn(e, self.tok.atomic)
            self.assertIn(e, self.tok.id)

    def test_build_keeps_learned_pieces_from_spelling_an_emoticon(self):
        # "xd" occurs as a word in the corpus, so the pair x+d is frequent; it must not be learned.
        self.assertNotIn(["x", "d"], self.data["merges"])
        self.assertNotIn(["o", "7"], self.data["merges"])

    def test_standalone_emoticon_is_one_token(self):
        for e in lm.EMOTICONS:
            with self.subTest(emoticon=e):
                self.assertEqual(self.tok.tokens(e), [e])
                self.assertEqual(self.tok.tokens(f"hi {e}"), self.tok.tokens("hi") + [SP, e])
                self.assertEqual(self.tok.tokens(f"{e} hi"), [e] + self.tok.tokens(" hi"))

    def test_emoticon_spacing_matches_emoji(self):
        self.assertEqual(self.tok.tokens("hi :)")[-2:], [SP, ":)"])
        self.assertEqual(self.tok.tokens("hi 😭")[-2:], [SP, "😭"])
        self.assertEqual(self.tok.tokens(":wheeze: :)"), [":wheeze:", SP, ":)"])

    def test_case_is_kept(self):
        self.assertEqual(self.tok.tokens("xD"), ["xD"])
        self.assertEqual(self.tok.tokens("XD"), ["XD"])
        self.assertEqual(self.tok.tokens("xd"), ["xd"])
        self.assertNotEqual(self.tok.tokens("xD"), self.tok.tokens("XD"))

    def test_not_standalone_tokenizes_as_before(self):
        for text in ["(see this):", "3:00", "a:)b", "c:/path", "x:D", ":)x", "wow:)", "<3x",
                     "xDx", "(:)", "https://example.com:8080", "ab:( cd"]:
            with self.subTest(text=text):
                self.assertEqual(self.tok.tokens(text), self.legacy.tokens(text))
                self.assertFalse(set(self.tok.tokens(text)) & set(lm.EMOTICONS))

    def test_round_trip_with_emoticons(self):
        texts = [":) hello", "hello :)", "hi :) there", "hi :)\nthere", ":(\n:)", ":) :) :)",
                 "hi  :D  :(  ", "  :)  ", ":)\n", "a\n:)", "😭 :D 😭", "😭:D😭", "😭 <3 😭",
                 "XD xD xd :c c: o7", "(:  ):  ", "Hello :-) World!", "end with ;_;",
                 "wow :'( and >:( ok", "x:) y", "T_T\n^^\n-_-", "xd XD Xd xDx", "Ford :3 😭",
                 "emoticon at the end :)", "\n\n:D\n\n", ":) 😭 :) 😭"]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(self.tok.decode(self.tok.tokens(text)), text)
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_learned_piece_named_like_emoticon_is_not_used(self):
        # A legacy tokenizer may hold "xd" as an ordinary word piece. It is not atomic, so it
        # must not be treated as the emoticon.
        data = {**self.legacy.data, "vocab": self.legacy.vocab + ["xd"]}
        tok = Tokenizer(data)
        self.assertEqual(tok.emoticons, ())
        self.assertNotIn("xd", tok.tokens("xd"))
        self.assertEqual(tok.decode(tok.tokens("xd")), "xd")


def without(data: dict, drop) -> Tokenizer:
    """The same tokenizer with some atomic tokens removed: the behaviour before they existed."""
    drop = set(drop)
    return Tokenizer({**data, "vocab": [t for t in data["vocab"] if t not in drop],
                      "atomic": [t for t in data["atomic"] if t not in drop]})


class ToneIndicatorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = build_tokenizer(Path(tmp.name), "hello there /j /lh :) ok ", [])
        self.tok = Tokenizer(self.data)
        self.legacy = without(self.data, lm.TONE_INDICATORS)

    def test_build_adds_every_tone_indicator_as_atomic(self):
        self.assertEqual(self.tok.tone_indicators, lm.TONE_INDICATORS)
        for t in lm.TONE_INDICATORS:
            self.assertIn(t, self.tok.atomic)
            self.assertIn(t, self.tok.id)

    def test_standalone_tone_is_one_token(self):
        for t in lm.TONE_INDICATORS:
            with self.subTest(tone=t):
                self.assertEqual(self.tok.tokens(t), [t])
                self.assertEqual(self.tok.tokens(f"hi {t}"), self.tok.tokens("hi") + [SP, t])
                self.assertEqual(self.tok.tokens(f"{t} hi"), [t] + self.tok.tokens(" hi"))

    def test_not_standalone_or_other_case_tokenizes_as_before(self):
        texts = ["and/or", "w/", "/play", "https://a/s", "1/2", "/js", "/J", "/j/j", "/lhjx", "x/j",
                 "/Lh", "/j.", "(/j)", "/nsrs,/nsrs", "/SRS"]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(self.tok.tokens(text), self.legacy.tokens(text))
                self.assertFalse(set(self.tok.tokens(text)) & set(lm.TONE_INDICATORS))

    def test_round_trip_with_tones(self):
        texts = ["lol /j", "/srs\nok", "ok /lh :)", "/j/j", "/genq /gen", "hi /J /j", "/lhj", " /j ",
                 "\n/s\n", "/nsrs,/nsrs", "and/or /j w/ /play", "/j :) /p"]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(self.tok.decode(self.tok.tokens(text)), text)
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_legacy_tokenizer_has_no_tone_indicators(self):
        self.assertEqual(self.legacy.tone_indicators, ())
        self.assertEqual(self.legacy.tokens("lol /j"), self.legacy.tokens("lol") + [SP] + self.legacy.tokens("/j"))


class NameTokenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = build_tokenizer(Path(tmp.name), "hello there ", [])
        self.tok = Tokenizer(self.data)
        self.legacy = without(self.data, lm.NAME_TOKENS)

    def test_build_adds_every_name_token_as_atomic(self):
        self.assertTrue(self.tok.names)
        for t in lm.NAME_TOKENS:
            self.assertIn(t, self.tok.atomic)
            self.assertIn(t, self.tok.id)

    def test_name_is_one_token_anywhere(self):
        self.assertEqual(self.tok.tokens("hi <name_2>!"), self.tok.tokens("hi") + [SP, "<name_2>"] + self.tok.tokens("!"))
        for text in ["<name_2>", "hi <name_2>!", "<name_3>'s cat", "<name_other> said", "a<name_2>b",
                     "<name_8>,<name_8>", "\n<name_1>\n", "<name_2>  <name_other>"]:
            with self.subTest(text=text):
                toks = self.tok.tokens(text)
                self.assertEqual(sum(t.startswith("<name_") for t in toks), text.count("<name_"))
                self.assertEqual(self.tok.decode(toks), text)
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_only_exact_name_markers_are_special(self):
        for text in ["<name_9>", "<name_>", "<NAME_2>", "<name_2", "name_2>", "<name_02>", "<name_other2>"]:
            with self.subTest(text=text):
                toks = self.tok.tokens(text)
                self.assertFalse(any(t in lm.NAME_TOKENS for t in toks))
                self.assertEqual(toks, self.legacy.tokens(text))
                self.assertEqual(self.tok.decode(toks), text)

    def test_partial_or_non_atomic_name_markers_are_rejected(self):
        partial = [t for t in self.data["vocab"] if t != "<name_8>"]
        with self.assertRaises(ValueError):
            Tokenizer({**self.data, "vocab": partial, "atomic": [t for t in self.data["atomic"] if t != "<name_8>"]})
        with self.assertRaises(ValueError):
            Tokenizer({**self.data, "atomic": [t for t in self.data["atomic"] if t != "<name_1>"]})


class MultiCorpusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.custom = self.root / "emoji.json"
        self.profiles = self.root / "profiles.json"
        self.custom.write_text("[]", encoding="utf-8")
        self.profiles.write_text(json.dumps({"profiles": {"1": {"actual_name": "Eraser"}}}), encoding="utf-8")
        self.a, self.b = self.root / "a", self.root / "b"
        self.a.mkdir()
        self.b.mkdir()
        self.write(self.a / "sessions.jsonl", [{"split": "train", "channel": "chat",
                                                 "msgs": [{"text": "alpha"}] * 100},
                                                {"split": "val", "channel": "chat", "msgs": [{"text": "omega"}]}])
        self.write(self.b / "sessions.jsonl", [{"split": "train", "channel": "dm", "msgs": [{"text": "beta"}] * 100}])
        self.write(self.root / "cat_lines_train.jsonl", [])
        self.write(self.a / "cat_lines_train.jsonl", [])

    @staticmethod
    def write(path: Path, rows: list) -> None:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    @contextmanager
    def patched(self, stdout=None):
        with patch.object(lm, "CORPUS", self.root), patch.object(lm, "EMOJIS", self.custom), \
                patch.object(lm, "PROFILES", self.profiles), redirect_stdout(stdout or StringIO()):
            yield

    def test_shares_scale_each_source_word_total(self):
        sources = [(self.a / "sessions.jsonl", 3.0, 10 ** 6), (self.b / "sessions.jsonl", 1.0, 10 ** 6)]
        words, _, _, channels, stats = lm._combine(sources)
        # Raw totals are 100 and 100; targets are 3/4 and 1/4 of 200.
        self.assertEqual(words["alpha"], 150)
        self.assertEqual(words["beta"], 50)
        self.assertNotIn("omega", words)  # val rows are never read
        self.assertEqual([s["word_total"] for s in stats], [100, 100])
        self.assertEqual([s["scale"] for s in stats], [1.5, 0.5])
        self.assertEqual(channels, {"chat": 100, "dm": 100})

    def test_cat_lines_count_into_their_own_source(self):
        self.write(self.a / "cat_lines_train.jsonl", [{"text": "gamma"}] * 10)
        words, _, _, _, stats = lm._combine([(self.a / "sessions.jsonl", 1.0, 10 ** 6)])
        self.assertEqual(words["gamma"], 10)
        self.assertEqual(stats[0]["word_total"], 110)

    def test_min_word_count_drops_rare_words(self):
        words = collections.Counter({"alpha": 100, "zebra": 1, "gamma": 2})
        self.assertEqual(list(lm._drop_rare(words, 2)), ["alpha", "gamma"])
        self.assertEqual(list(lm._drop_rare(words, 1)), ["alpha", "zebra", "gamma"])

    def test_sampling_reads_a_spread_of_rows_and_stops_at_max_chars(self):
        # Distinct rows, mostly text: the sample is chosen by hashing each line, so identical
        # lines stand or fall together, and a row of text is most of its bytes.
        rows = [{"split": "train", "channel": "chat", "msgs": [{"text": f"row{i} " + "abc " * 100}]}
                for i in range(100)]
        self.write(self.b / "sessions.jsonl", rows)
        words, _, _, _, stats = lm._combine([(self.b / "sessions.jsonl", 1.0, 4000)])
        st = stats[0]
        self.assertLess(st["rows_read"], 100)  # stopped early
        self.assertGreaterEqual(st["chars"], 4000)
        self.assertLess(st["chars"], 4000 + 410)  # stops after the one row that reaches the cap
        # Kept rows come from across the part of the file that was read, not only its first lines.
        self.assertGreater(max(int(w[3:]) for w in words if w.startswith("row")), 20)

    def test_train_with_sources_prints_one_line_per_source(self):
        out = self.root / "multi.json"
        buf = StringIO()
        with self.patched(buf):
            lm.train([50], out, [(self.a / "sessions.jsonl", 3.0, 10 ** 6),
                                 (self.b / "sessions.jsonl", 1.0, 10 ** 6)], min_word_count=2)
        lines = [json.loads(line) for line in buf.getvalue().splitlines() if line.startswith("{")]
        self.assertEqual([round(x["scale"], 2) for x in lines], [1.5, 0.5])
        self.assertTrue(all({"source", "rows_read", "rows_kept", "chars", "word_total", "scale"} <= x.keys()
                            for x in lines))
        self.assertTrue(out.exists())

    def test_sources_none_matches_one_full_source(self):
        self.write(self.root / "sessions.jsonl",
                   [{"split": "train", "channel": "chat", "msgs": [{"text": "alpha beta :) /j <name_2>! " * 30}]}])
        default_out, single_out = self.root / "default.json", self.root / "single.json"
        with self.patched():
            lm.train([300], default_out)
            lm.train([300], single_out, [(self.root / "sessions.jsonl", 1.0, 10 ** 9)], min_word_count=1)
        self.assertEqual(json.loads(default_out.read_text(encoding="utf-8")),
                         json.loads(single_out.read_text(encoding="utf-8")))

    def test_cli_parses_source_and_min_word_count(self):
        argv = ["lm_tokenizer.py", "train", "--pieces", "10", "--source", "a.jsonl", "3", "1000",
                "--source", "b.jsonl", "1", "500", "--min-word-count", "2"]
        with patch.object(lm, "train") as train, patch("sys.argv", argv):
            lm.main()
        self.assertEqual(train.call_args.args, ([10], None, [(Path("a.jsonl"), 3.0, 1000),
                                                             (Path("b.jsonl"), 1.0, 500)], 2))


ROOT = Path(__file__).resolve().parent.parent
# Local tokenizer files (gitignored), keyed by the first 16 hex of their sha256, with the sha256 of
# [[tokens(text), decode(tokens(text))] for text in COMPAT_TEXTS] as produced by lm_tokenizer.py
# BEFORE emoticons were added (2026-11-25). A file that is missing or has changed is skipped.
REAL_TOKENIZERS = {
    ROOT / "cache/tomcat_lm/corpus_v2/tokenizer_6000.json": "3f64eab758fd87d0",
    ROOT / "cache/tomcat_lm/corpus/tokenizer_6000.json": "f00ea42389e092a5",
}
LEGACY_OUTPUT_SHA256 = "ce28269fc2d6b49791d6c5fe6010fda774cb8585affc63c0f8b21c21e1e4913b"
COMPAT_TEXTS = [
    "hello there, how are you?", ":) :( (: ): :3 xD <3 :/ ;)", "I love this :D lol", "XD XD xD xd",
    "c:/path/to/file", "see (this):", "3:00 pm", "https://example.com/a?b=1", "<url> and @user and #channel",
    "email a.b@c.com now", "emoji 😭😭 and ❤️ 👍🏽", "custom :wheeze: and :dance: here", ":foreign:",
    "Ford F-150 and Mr Smith!", "DON'T do it, O’Brien's", "line one\nline two\n\n:)", "  double  spaces  ",
    "tab\there", "numbers 1,234.56 and 2026", "100% sure?! (really) [yes] {no}", "ALL CAPS WORDS",
    "MixedCase Words", "café İ 中文", "a:)b", "x:D", "o7 o7", "T_T ;_; ^^", "1️⃣ :) 🇺🇸", "",
    "   ", "\n", "😭:)😭", "wow :-) :-( :'(", "i'm sure :) lol\n\nok:D", "BigCat & TheBoss #1 !!!",
]


class BackwardCompatTests(unittest.TestCase):
    def test_real_tokenizers_tokenize_exactly_as_before(self):
        checked = 0
        for path, file_hash in REAL_TOKENIZERS.items():
            if not path.exists():
                continue
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest()[:16] != file_hash:
                continue
            tok = lm.Tokenizer(json.loads(raw.decode("utf-8")))
            self.assertEqual(tok.emoticons, ())
            out = [[tok.tokens(text), tok.decode(tok.tokens(text))] for text in COMPAT_TEXTS]
            digest = hashlib.sha256(json.dumps(out, ensure_ascii=False).encode()).hexdigest()
            self.assertEqual(digest, LEGACY_OUTPUT_SHA256, path.name)
            checked += 1
        if not checked:
            self.skipTest("no local tokenizer file found")


if __name__ == "__main__":
    unittest.main()
