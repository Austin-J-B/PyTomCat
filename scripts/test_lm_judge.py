import unittest

import lm_judge


def session(sid, channel, msgs, split="train"):
    return {"id": sid, "split": split, "channel": channel, "year": 2026, "msgs": msgs}


class CandidatesTest(unittest.TestCase):
    def test_picks_reply_events_and_marks_parent(self):
        s = session("a", "general", [
            {"s": 1, "text": "anyone going to coba tonight"},
            {"s": 2, "text": "unrelated chatter here"},
            {"s": 3, "text": "yeah i can go", "re": 1},
        ])
        [item] = lm_judge.candidates([s], 5, 0)
        self.assertEqual(item["id"], "a:2")
        self.assertEqual(item["context"][item["parent"]]["text"], "anyone going to coba tonight")
        self.assertEqual((item["speaker"], item["re"], item["real"]), (3, 1, "yeah i can go"))

    def test_skips_non_train_pings_and_short_parents(self):
        sessions = [
            session("v", "general", [{"s": 1, "text": "is twix around today"}, {"s": 2, "text": "yes she is", "re": 1}], split="val"),
            session("p", "general", [{"s": 1, "text": "is twix around today"}, {"s": 2, "text": "@someone look", "re": 1}]),
            session("q", "general", [{"s": 1, "text": "ok"}, {"s": 2, "text": "yes she is", "re": 1}]),
            session("r", "general", [{"s": 1, "text": "is twix around today"}, {"s": 1, "text": "me again", "re": 1}]),
        ]
        self.assertEqual(lm_judge.candidates(sessions, 5, 0), [])

    def test_caps_each_channel_and_skips_bot_channels(self):
        msgs = [{"s": 1, "text": "who fed at lot 50"}, {"s": 2, "text": "i did this morning", "re": 1}]
        sessions = ([session(f"g{i}", "general", msgs) for i in range(50)]
                    + [session(f"f{i}", "feeding-team", msgs) for i in range(50)]
                    + [session(f"b{i}", "bot-spam", msgs) for i in range(50)])
        picked = lm_judge.candidates(sessions, 20, 0)
        channels = [p["channel"] for p in picked]
        self.assertNotIn("bot-spam", channels)
        self.assertLessEqual(max(channels.count(c) for c in set(channels)), int(20 * lm_judge.CHANNEL_CAP))

    def test_validation_selection_excludes_train_and_test(self):
        msgs = [{"s": 1, "text": "who fed at lot 50"}, {"s": 2, "text": "i did this morning", "re": 1}]
        sessions = [session(split, "general", msgs, split=split) for split in ("train", "val", "test")]
        [item] = lm_judge.candidates(sessions, 5, 0, split="val")
        self.assertEqual(item["id"], "val:1")


class TallyTest(unittest.TestCase):
    def test_counts_wins_against_times_shown(self):
        labels = [{"pick": "d1", "sources": ["d1", "r1"]}, {"pick": "none", "sources": ["d1", "r1", "real"]}]
        text = lm_judge.tally(labels)
        self.assertIn("2 judged; none-make-sense 1", text)
        self.assertIn("d1 1/2", text)
        self.assertIn("real 0/1", text)


if __name__ == "__main__":
    unittest.main()
