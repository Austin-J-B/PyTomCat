"""Focused regression tests for dense-line member provenance."""
import unittest

if __package__:
    from .lm_build_corpus import CUSTOM, member_excerpt, verified_member_excerpt
    from .lm_build_scenes import tidy
else:
    from lm_build_corpus import CUSTOM, member_excerpt, verified_member_excerpt
    from lm_build_scenes import tidy


def record(text="Eraser is sleeping", **changes):
    message = {"channel": "cats", "thread_of": None, "author_bot": False,
               "type": 0, "ts": "2025-05-03T18:00:00+00:00", "content": text}
    message.update(changes)
    return message


def scene_for(message):
    return {"channel": "cats", "day": "2025-05-03", "messages": [
        {"n": 1, "text": tidy(message["content"]).strip()},
        {"n": 2, "text": "Another member message"},
    ]}


class MemberProvenanceTests(unittest.TestCase):
    def test_contiguous_cited_text_preserves_case(self):
        message = record()
        scene = scene_for(message)
        self.assertEqual(verified_member_excerpt(message, scene, [1], "Eraser is"), "Eraser is")
        self.assertIsNone(verified_member_excerpt(message, scene, [1], "eraser is"))
        self.assertIsNone(verified_member_excerpt(message, scene, [1], "Eraser sleeping"))
        self.assertIsNone(verified_member_excerpt(message, scene, [2], "Eraser is"))
        self.assertIsNone(verified_member_excerpt(message, scene, [1], ""))

    def test_scene_channel_day_and_complete_message_must_match(self):
        message = record()
        scene = scene_for(message)
        for change in ({"channel": "elsewhere"}, {"ts": "2025-05-04T18:00:00+00:00"},
                       {"content": "Eraser is sleeping elsewhere"}):
            with self.subTest(change=change):
                self.assertIsNone(verified_member_excerpt({**message, **change}, scene, [1], "Eraser is"))

    def test_only_eligible_human_messages_qualify(self):
        for change in ({"author_bot": True}, {"type": 6}, {"channel": "logging"},
                       {"thread_of": "logging"}, {"content": "```Eraser is sleeping```"},
                       {"content": "x" * 701}):
            message = record(**change)
            scene = scene_for(message)
            with self.subTest(change=change):
                self.assertIsNone(verified_member_excerpt(message, scene, [1], message["content"]))
        reply = record(type=19)
        self.assertEqual(verified_member_excerpt(reply, scene_for(reply), [1], "Eraser"), "Eraser")

    def test_emoji_fragment_is_not_member_typed_placeholder(self):
        for text in ("<:wave:123>", "<a:wave:123>"):
            message = record(text)
            self.assertIsNone(verified_member_excerpt(message, scene_for(message), [1], ":wave:"))

    def test_later_safe_occurrence_is_used(self):
        message = record("<:wave:123> then :wave:")
        self.assertEqual(verified_member_excerpt(message, scene_for(message), [1], ":wave:"), ":wave:")

    def test_overlapping_emoji_is_rejected_even_for_partial_text(self):
        text = "<:wave:123> wave"
        spans = [m.span() for m in CUSTOM.finditer(text)]
        self.assertEqual(member_excerpt(text, "wave", spans), "wave")
        self.assertIsNone(member_excerpt("<:wave:123>", "wave", [(0, len("<:wave:123>"))]))


if __name__ == "__main__":
    unittest.main()
