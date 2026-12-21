"""Tests for --reply-quote in lm_build_corpus.py (fake sessions only, no Discord export)."""
import collections
import unittest

if __package__:
    from .lm_build_corpus import plan_reply_quotes, reply_quote
else:
    from lm_build_corpus import plan_reply_quotes, reply_quote


def plan(texts, parents, slotted=None, words=3):
    """Run the planner on one session. ids are "1".."n"; parents are 1-based ids or None."""
    ids = [str(i + 1) for i in range(len(texts))]
    parent_ids = [None if p is None else str(p) for p in parents]
    slotted = slotted or [p is not None for p in parents]
    counts = collections.Counter()
    quotes = plan_reply_quotes(ids, parent_ids, texts, slotted, words, counts)
    return quotes, counts


class ReplyQuoteTextTests(unittest.TestCase):
    def test_first_words_are_an_exact_prefix(self):
        text = "aaa bbb  ccc\nddd eee"
        self.assertEqual(reply_quote(text, 2), "aaa bbb")
        self.assertEqual(reply_quote(text, 3), "aaa bbb  ccc")
        self.assertEqual(reply_quote(text, 4), "aaa bbb  ccc\nddd")
        self.assertTrue(text.startswith(reply_quote(text, 4)))

    def test_whole_text_when_shorter_than_limit(self):
        self.assertEqual(reply_quote("aaa bbb", 12), "aaa bbb")

    def test_zero_or_blank_gives_nothing(self):
        self.assertEqual(reply_quote("aaa bbb", 0), "")
        self.assertEqual(reply_quote("   \n ", 5), "")
        self.assertEqual(reply_quote("", 5), "")

    def test_punctuation_and_emoji_placeholders_kept_as_stored(self):
        text = ":cat_face: <xemoji> ok, 'quoted' -- yes?!"
        self.assertEqual(reply_quote(text, 3), ":cat_face: <xemoji> ok,")


class PlanReplyQuotesTests(unittest.TestCase):
    def test_non_adjacent_parent_is_quoted(self):
        # message 3 replies to message 1; message 2 sits between them.
        texts = ["aaa bbb ccc ddd", "xxx", "yyy zzz"]
        quotes, counts = plan(texts, [None, None, 1], words=3)
        self.assertEqual(quotes, {2: "aaa bbb ccc"})
        self.assertEqual(counts["replies"], 1)
        self.assertEqual(counts["quoted"], 1)
        self.assertEqual(counts["quoted_words"], 3)

    def test_immediately_preceding_parent_is_not_quoted(self):
        texts = ["aaa bbb", "ccc ddd"]
        quotes, counts = plan(texts, [None, 1], words=3)
        self.assertEqual(quotes, {})
        self.assertEqual(counts["parent_immediately_before"], 1)
        self.assertEqual(counts["quoted"], 0)

    def test_parent_outside_session_is_not_quoted(self):
        texts = ["aaa bbb", "ccc ddd", "eee fff"]
        quotes, counts = plan(texts, [None, None, 99], words=3)
        self.assertEqual(quotes, {})
        self.assertEqual(counts["parent_outside_session"], 1)
        self.assertEqual(counts["replies"], 1)

    def test_later_message_is_not_a_parent(self):
        texts = ["aaa bbb", "ccc ddd", "eee fff"]
        quotes, counts = plan(texts, [3, None, None], words=3)
        self.assertEqual(quotes, {})
        self.assertEqual(counts["parent_outside_session"], 1)

    def test_reply_without_slot_marker_is_not_quoted(self):
        # The replied-to author lost their slot, so there is no "<re> <slot>" to follow.
        texts = ["aaa bbb", "ccc", "ddd eee"]
        quotes, counts = plan(texts, [None, None, 1], slotted=[True, True, False], words=3)
        self.assertEqual(quotes, {})
        self.assertEqual(counts["no_slot_marker"], 1)

    def test_parent_without_words_is_not_quoted(self):
        texts = ["   ", "ccc", "ddd eee"]
        quotes, counts = plan(texts, [None, None, 1], words=3)
        self.assertEqual(quotes, {})
        self.assertEqual(counts["parent_without_words"], 1)

    def test_only_the_reply_gets_a_quote_not_the_parent(self):
        texts = ["aaa bbb ccc", "ddd", "eee fff ggg", "hhh"]
        quotes, _ = plan(texts, [None, None, None, 1], words=2)
        self.assertEqual(quotes, {3: "aaa bbb"})

    def test_counts_add_up(self):
        texts = ["a1 b1", "a2 b2", "a3 b3", "a4 b4", "a5 b5"]
        # message 3 -> 1 and message 4 -> 2 skip a message (quoted); message 5 -> 4 is adjacent.
        parents = [None, None, 1, 2, 4]
        quotes, counts = plan(texts, parents, words=5)
        self.assertEqual(counts["replies"], 3)
        self.assertEqual(counts["quoted"], 2)
        self.assertEqual(counts["parent_immediately_before"], 1)
        self.assertEqual(counts["replies"], counts["quoted"] + counts["parent_immediately_before"]
                         + counts["parent_outside_session"] + counts["no_slot_marker"]
                         + counts["parent_without_words"])
        self.assertEqual(quotes, {2: "a1 b1", 3: "a2 b2"})

    def test_zero_words_quotes_nothing(self):
        quotes, counts = plan(["aaa bbb", "ccc", "ddd"], [None, None, 1], words=0)
        self.assertEqual(quotes, {})
        self.assertEqual(counts["quoted"], 0)

    def test_quote_is_literal_substring_of_stored_parent(self):
        texts = ["Hello there, friend!\nHow are you", "x", "y", "z"]
        quotes, _ = plan(texts, [None, None, None, 1], words=4)
        self.assertIn(quotes[3], texts[0])
        self.assertTrue(texts[0].startswith(quotes[3]))
        self.assertEqual(quotes[3], "Hello there, friend!\nHow")


if __name__ == "__main__":
    unittest.main()
