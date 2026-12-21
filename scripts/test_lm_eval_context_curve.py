"""Unit tests for the history-cap prefix builder. Fake token ids only."""
import unittest

import lm_eval_context_curve as curve


class BuildPrefixTests(unittest.TestCase):
    def setUp(self):
        self.header = [1, 2, 3]
        self.bodies = [[10, 11], [20, 21, 22], [30], [40, 41, 42, 43]]  # oldest first

    def test_cap_zero_is_header_only(self):
        self.assertEqual(curve.build_prefix(self.header, self.bodies, 0), self.header)

    def test_takes_whole_most_recent_messages_in_order(self):
        # newest first: 4 tokens fits, then 1 more -> 5, then 3 -> 8 > 6 stops
        got = curve.build_prefix(self.header, self.bodies, 6)
        self.assertEqual(got, self.header + [30] + [40, 41, 42, 43])

    def test_never_exceeds_cap(self):
        for cap in range(0, 12):
            got = curve.build_prefix(self.header, self.bodies, cap)
            history = len(got) - len(self.header)
            self.assertLessEqual(history, cap)

    def test_stops_at_first_message_that_does_not_fit(self):
        # cap 5: newest (4) fits, next (1) makes 5 and fits, next (3) does not,
        # so the walk stops and the 2-token message before it is not used.
        got = curve.build_prefix(self.header, self.bodies, 5)
        self.assertEqual(got, self.header + [30, 40, 41, 42, 43])

    def test_no_earlier_messages(self):
        self.assertEqual(curve.build_prefix(self.header, [], 440), self.header)

    def test_whole_messages_only(self):
        # cap 9: 4 + 1 + 3 = 8 fits; the next 2-token message would make 10
        got = curve.build_prefix(self.header, self.bodies, 9)
        self.assertEqual(got, self.header + [20, 21, 22, 30, 40, 41, 42, 43])

    def test_negative_cap_rejected(self):
        with self.assertRaises(ValueError):
            curve.build_prefix(self.header, self.bodies, -1)


if __name__ == "__main__":
    unittest.main()
