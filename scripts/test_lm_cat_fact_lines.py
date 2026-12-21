import unittest

import lm_cat_fact_lines as lines


class RestyleTest(unittest.TestCase):
    def test_deterministic_and_only_changes_case(self):
        text = "i think twix is the small brown tabby"
        out = lines.restyle(text, "syn_twix_0|1", ["twix"])
        self.assertEqual(out, lines.restyle(text, "syn_twix_0|1", ["twix"]))
        self.assertEqual(out.lower(), text)

    def test_mix_of_capitals_matches_real_rates(self):
        outs = [lines.restyle("i saw tax evasion at coba", f"k{n}|0", ["tax evasion"]) for n in range(2000)]
        starts = sum(o[0].isupper() for o in outs) / len(outs)
        self.assertAlmostEqual(starts, 0.45 + 0.55 * 0.14, delta=0.05)  # "I ..." also counts as a capital start
        self.assertTrue(any("Tax Evasion" in o for o in outs))
        self.assertTrue(any(o == "i saw tax evasion at coba" for o in outs))

    def test_capital_start_does_not_touch_second_word(self):
        outs = {lines.restyle("i think so", f"k{n}|0", []) for n in range(200)}
        self.assertTrue(outs <= {"i think so", "I think so"})


if __name__ == "__main__":
    unittest.main()
