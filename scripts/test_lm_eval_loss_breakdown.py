"""Unit tests for the loss-breakdown categoriser. Fake token strings only."""
import unittest

from lm_eval_loss_breakdown import Lexicon, classify
from lm_tokenizer import SP

LEX = Lexicon(protected={"eraser"}, custom={"wheeze"},
              atomic={"<eom>", "<eos>", "<re>", "<s1>", "<s2>", "<photo>", "<img>", "<url>",
                      "@user", "<xemoji>", "<emoji_rare>", "<cap>", "<nl>", SP, "."})


def cats(tokens):
    return [c for c, _ in classify(tokens, LEX)]


class CategoriserTests(unittest.TestCase):
    def test_message_with_capital_and_punctuation(self):
        got = cats(["<s1>", "<cap>", "▁hi", "▁there", ".", "<eom>"])
        self.assertEqual(got, ["speaker", "word_start", "word_start", "word_start",
                               "punctuation", "end_of_message"])

    def test_piece_without_space_mark_continues_word(self):
        self.assertEqual(cats(["<s1>", "hel", "lo"]), ["speaker", "word_start", "word_continuation"])

    def test_reply_marker_and_slot(self):
        self.assertEqual(cats(["<s1>", "<re>", "<s2>", "▁ok", "<eom>"]),
                         ["speaker", "reply_marker", "reply_marker", "word_start", "end_of_message"])

    def test_attachment_span_includes_cat_names(self):
        self.assertEqual(cats(["<s1>", "▁hi", "<photo>", "▁eraser", "<eom>"]),
                         ["speaker", "word_start", "attachment", "attachment", "end_of_message"])

    def test_cat_name_in_text(self):
        self.assertEqual(cats(["<s1>", "▁my", "▁eraser", "<eom>"]),
                         ["speaker", "word_start", "cat_name", "end_of_message"])

    def test_emoji_url_byte(self):
        got = cats(["<s1>", ":wheeze:", "<xemoji>", "\U0001F62D", "<url>", "@user", "<0x40>", "<eom>"])
        self.assertEqual(got, ["speaker", "emoji", "emoji", "emoji", "url_or_mention",
                               "url_or_mention", "byte", "end_of_message"])

    def test_apostrophe_keeps_word_open(self):
        self.assertEqual(cats(["<s1>", "▁don", "’", "t", "<eom>"]),
                         ["speaker", "word_start", "punctuation", "word_continuation", "end_of_message"])

    def test_case_marker_takes_next_token_category(self):
        got = classify(["<s1>", "<mixed>", "<upper0>", "hi", "<low>", "ya"], LEX)
        # <mixed>, <upper0> and "hi" start the word; <low> and "ya" continue it
        self.assertEqual([c for c, _ in got], ["speaker", "word_start", "word_start", "word_start",
                                               "word_continuation", "word_continuation"])

    def test_text_position_counts_content_only(self):
        got = classify(["<s1>", "▁a", "<photo>", "▁eraser", "<eom>", "<s2>", "▁b"], LEX)
        self.assertEqual([p for _, p in got], [0, 1, 0, 0, 0, 0, 1])

    def test_word_after_punctuation_without_space_is_start(self):
        self.assertEqual(cats(["<s1>", "▁a", ".", "b", "<eom>"])[3], "word_start")


if __name__ == "__main__":
    unittest.main()
