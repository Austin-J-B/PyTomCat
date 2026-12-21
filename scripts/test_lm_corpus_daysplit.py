"""Tests for the day-mode validation split in lm_build_corpus.py."""
import datetime as dt
import hashlib
import unittest

if __package__:
    from .lm_build_corpus import TEST_FROM, h, is_held_day, split_for
else:
    from lm_build_corpus import TEST_FROM, h, is_held_day, split_for


def days_from(start: str, count: int):
    first = dt.date.fromisoformat(start)
    return [(first + dt.timedelta(n)).isoformat() for n in range(count)]


def first_held_day(modulus: int, start="2022-01-01") -> str:
    for day in days_from(start, 3000):
        if is_held_day(day, modulus, quiz_day=False):
            return day
    raise AssertionError("no held-out day found")


class DaySplitTests(unittest.TestCase):
    def test_held_choice_is_deterministic_and_matches_sha256(self):
        for day in days_from("2023-05-01", 200):
            expected = int(hashlib.sha256(day.encode("utf-8")).hexdigest(), 16) % 50 == 0
            self.assertEqual(is_held_day(day, 50, quiz_day=False), expected)
            self.assertEqual(is_held_day(day, 50, quiz_day=False), is_held_day(day, 50, quiz_day=False))
        forward = [is_held_day(d, 50, False) for d in days_from("2023-05-01", 200)]
        backward = [is_held_day(d, 50, False) for d in reversed(days_from("2023-05-01", 200))]
        self.assertEqual(forward, list(reversed(backward)))

    def test_every_session_of_a_held_day_lands_in_val(self):
        day = first_held_day(50)
        channels = ["general", "cats", "pets-in-the-yard", "photos"]
        for channel_sid in (f"{c}_{n}" for c in channels for n in (1, 2, 99999, 4000000)):
            self.assertEqual(split_for(day, channel_sid, False, False, "day", 50), "val")

    def test_held_day_is_val_for_any_channel_even_without_val_sessions(self):
        # Channel identity is not part of the rule: the whole calendar day moves together.
        day = first_held_day(50)
        self.assertEqual(split_for(day, "x_1", False, False, "day", 50), "val")
        self.assertEqual(split_for(day, "y_1", False, False, "day", 50), "val")

    def test_unheld_day_goes_to_train_in_day_mode(self):
        day = next(d for d in days_from("2022-01-01", 200) if not is_held_day(d, 50, False))
        self.assertEqual(split_for(day, "a_1", False, False, "day", 50), "train")

    def test_test_split_takes_precedence(self):
        self.assertFalse(is_held_day(TEST_FROM, 1, quiz_day=False))
        self.assertEqual(split_for(TEST_FROM, "a_1", False, False, "day", 1), "test")
        self.assertEqual(split_for("2026-12-01", "a_1", True, True, "day", 1), "test")

    def test_quiz_session_takes_precedence_over_val(self):
        day = first_held_day(1)  # modulus 1 holds every day before the test split
        self.assertEqual(split_for(day, "quiz_1", True, True, "day", 1), "quiz")

    def test_quiz_day_is_never_held_out(self):
        day = first_held_day(1)
        # Another channel on a quiz day stays out of val; quiz days are never held out.
        self.assertFalse(is_held_day(day, 1, quiz_day=True))
        self.assertEqual(split_for(day, "other_1", False, True, "day", 1), "train")

    def test_default_session_mode_is_unchanged(self):
        for day in ("2022-02-02", "2025-07-07", TEST_FROM):
            for sid in ("cats_1", "general_77", "x_123456"):
                expected = ("test" if day >= TEST_FROM else
                            "val" if h(sid) % 100 == 0 else "train")
                self.assertEqual(split_for(day, sid, False, False, "session", 50), expected)
                # Modulus and day-quiz flags have no effect in session mode.
                self.assertEqual(split_for(day, sid, False, False, "session", 1), expected)
                self.assertEqual(split_for(day, sid, False, True, "session", 7), expected)

    def test_default_session_mode_quiz_and_test_precedence(self):
        self.assertEqual(split_for("2022-02-02", "a_1", True, False, "session", 50), "quiz")
        self.assertEqual(split_for("2026-11-01", "a_1", True, False, "session", 50), "test")


if __name__ == "__main__":
    unittest.main()
