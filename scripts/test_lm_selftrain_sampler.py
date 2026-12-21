"""The self-train slice in lm_train: reply-only targets, weighted draws, optional tag."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_train as lm
from lm_tokenizer import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = ROOT / "cache" / "tomcat_lm" / "corpus_v2" / "tokenizer_6000.json"


def row(tok, text, reply, weight):
    tokens = tok.session_tokens({"year": 2025, "channel": "general", "msgs": [{"s": 2, "re": 1, "text": reply}]},
                                tags=True)
    reply_tokens = tokens[tokens.index("<re>") + 2:-1]  # through <eom>
    return {"year": 2025, "channel": "general", "context": [{"s": 1, "text": text}], "speaker": 2, "re": 1,
            "tokens": reply_tokens, "text": reply, "weight": weight}


class SelfTrainSamplerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not TOKENIZER_PATH.exists():
            raise unittest.SkipTest("v2 6k tokenizer not built")
        cls.tok = Tokenizer.load(TOKENIZER_PATH)

    def sampler(self, rows, tag=None, length=256):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "train.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            return lm.SelfTrainSampler([path], self.tok, length, random.Random(0), tag)

    def test_only_the_reply_is_a_target(self):
        s = self.sampler([row(self.tok, "should i grab one for the lot", "yes please grab two", 1.0)])
        ids, start = next(s)
        vocab = self.tok.vocab
        self.assertEqual([vocab[i] for i in ids[start - 3:start]], ["<s2>", "<re>", "<s1>"])
        self.assertEqual(vocab[ids[-1]], "<eom>")
        self.assertEqual(self.tok.decode([vocab[i] for i in ids[start:-1]]).strip(), "yes please grab two")
        x, y = lm.make_batch([ids], 0, "cpu", [set(range(1, start))])
        targets = [t for t in y[0].tolist() if t != -100]
        self.assertEqual(targets, ids[start:])  # reply tokens and <eom> only

    def test_draws_follow_weights(self):
        s = self.sampler([row(self.tok, "hi", "first", 9.0), row(self.tok, "hi", "second", 1.0)])
        first = next(s)[0]
        share = sum(next(s)[0] == first for _ in range(2000)) / 2000
        self.assertGreater(share, 0.8)

    def test_tag_goes_after_bos(self):
        ids, start = next(self.sampler([row(self.tok, "hi", "yo", 1.0)], tag="<0x02>"))
        self.assertEqual([self.tok.vocab[i] for i in ids[:2]], ["<bos>", "<0x02>"])
        untagged, plain_start = next(self.sampler([row(self.tok, "hi", "yo", 1.0)]))
        self.assertEqual(start, plain_start + 1)

    def test_too_long_rows_are_skipped(self):
        s = self.sampler([row(self.tok, "word " * 200, "yo", 1.0), row(self.tok, "hi", "yo", 1.0)], length=64)
        self.assertEqual((len(s.rows), s.skipped), (1, 1))


if __name__ == "__main__":
    unittest.main()
