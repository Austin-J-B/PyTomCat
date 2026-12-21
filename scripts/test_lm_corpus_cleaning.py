"""Tests for --slot-mode lru and --strict-ambiguous-cats in lm_build_corpus.py."""
import random
import re
import unittest

if __package__:
    from .lm_build_corpus import AMBIGUOUS_CAT_WORDS, SpeakerSlots, session_cats_strict, session_slots
else:
    from lm_build_corpus import AMBIGUOUS_CAT_WORDS, SpeakerSlots, session_cats_strict, session_slots

ROSTER_RE = re.compile(r"\b(" + "|".join(["angel", "dodge", "pumpkin", "stop"]) + r")\b", re.I)


def chain(authors, replies=None):
    """Rows (id, author, reply) for one session; ids are the 1-based positions."""
    replies = replies or {}
    return [(str(i + 1), a, replies.get(i + 1) and str(replies[i + 1])) for i, a in enumerate(authors)]


def nine_then_return():
    # a1..a8 speak in order (ids 1-8), a2..a8 speak again (9-15), a9 arrives (16), a1 returns (17).
    authors = [f"a{n}" for n in range(1, 9)] + [f"a{n}" for n in range(2, 9)] + ["a9", "a1"]
    return chain(authors)


class LruSlotTests(unittest.TestCase):
    def test_up_to_eight_authors_identical_to_wrap(self):
        rng = random.Random(7)
        for _ in range(200):
            pool = [f"x{n}" for n in range(rng.randint(1, 8))]
            authors = [rng.choice(pool) for _ in range(rng.randint(1, 80))]
            replies = {i: rng.randint(1, i - 1) for i in range(2, len(authors) + 1) if rng.random() < 0.5}
            rows = chain(authors, replies)
            self.assertEqual(session_slots(rows, "lru"), session_slots(rows, "wrap"))

    def test_wrap_ninth_author_shares_slot_one(self):
        placed = session_slots(nine_then_return(), "wrap")
        self.assertEqual(placed[15][0], 1)   # a9 in wrap mode
        self.assertEqual(placed[0][0], 1)    # a1 still in wrap mode

    def test_ninth_author_takes_least_recently_active_slot(self):
        placed = session_slots(nine_then_return(), "lru")
        self.assertEqual(placed[15][0], 1)   # a9 takes slot 1: a1 spoke least recently
        self.assertEqual(placed[7][0], 8)    # a8 kept slot 8 through its first message
        self.assertEqual(placed[1][0], 2)

    def test_evicted_author_returns_with_least_recent_slot(self):
        slots = SpeakerSlots("lru")
        for a in [f"a{n}" for n in range(1, 9)] + [f"a{n}" for n in range(2, 9)] + ["a9"]:
            slots.speak(a)
        self.assertIsNone(slots.current("a1"))
        # Holders now a2..a9; a2 spoke least recently (its message is before a3..a8's repeats).
        self.assertEqual(slots.speak("a1"), 2)
        self.assertIsNone(slots.current("a2"))
        self.assertEqual(slots.current("a9"), 1)

    def test_reply_dropped_when_target_lost_its_slot(self):
        authors = ["a1"] + [f"a{n}" for n in range(2, 10)]   # a9 evicts a1
        rows = chain(authors, {9: 1})                          # a9 replies to a1's message
        placed = session_slots(rows, "lru")
        self.assertEqual(placed[8], (1, None))

    def test_reply_points_at_current_slot(self):
        authors = [f"a{n}" for n in range(1, 10)] + ["a1", "a9"]
        rows = chain(authors, {11: 10, 3: 1})   # id 11 (a9) replies to id 10 (a1, who now holds slot 2)
        placed = session_slots(rows, "lru")
        self.assertEqual(placed[9], (2, None))  # a1 back in slot 2: evicted a2, the least recent
        self.assertEqual(placed[10], (1, 2))    # a9 slot 1; reply points at a1's current slot 2, not old 1
        self.assertEqual(placed[2], (3, 1))     # wrap-free early reply still points at a1's slot 1

    def test_reply_only_within_session(self):
        rows = [("5", "a1", "99")]               # reply to a message not in this session
        self.assertEqual(session_slots(rows, "lru"), [(1, None)])


class StrictAmbiguousCatTests(unittest.TestCase):
    def cats(self, texts, photos=()):
        return session_cats_strict(list(texts), list(photos), ROSTER_RE)

    def test_list_covers_required_names(self):
        for name in ("stop", "chance", "butter", "pumpkin", "rubber", "dumpster", "stove",
                     "princess", "angel", "redacted"):
            self.assertIn(name, AMBIGUOUS_CAT_WORDS)

    def test_rule_a_photo_label_supports_the_word(self):
        self.assertIn("angel", self.cats(["the angel is here"], ["angel"]))
        self.assertNotIn("angel", self.cats(["the angel is here"]))

    def test_rule_b_session_has_another_cat(self):
        self.assertIn("angel", self.cats(["dodge was here and the angel too"]))
        self.assertIn("angel", self.cats(["the angel too"], ["dodge"]))  # photo counts as the other cat
        self.assertNotIn("angel", self.cats(["the angel too"]))

    def test_rule_c_capitalised_mid_sentence(self):
        self.assertIn("angel", self.cats(["yesterday we saw Angel"]))
        self.assertIn("pumpkin", self.cats(["ok what about Pumpkin?"]))

    def test_rejected_capitalised_at_message_start_or_sentence_start(self):
        self.assertNotIn("angel", self.cats(["Angel came in"]))
        self.assertNotIn("angel", self.cats(["Hi. Angel came in"]))
        self.assertNotIn("angel", self.cats(["hi! Angel came in"]))
        self.assertNotIn("angel", self.cats(["that is an angel"]))
        self.assertNotIn("angel", self.cats(["ok", "Angel came"]))  # first word of its own message

    def test_photo_labels_always_count(self):
        self.assertIn("Dodge", self.cats(["nothing here"], ["Dodge"]))

    def test_non_ambiguous_text_match_always_counts(self):
        self.assertEqual(self.cats(["dodge"]), {"dodge"})


if __name__ == "__main__":
    unittest.main()
