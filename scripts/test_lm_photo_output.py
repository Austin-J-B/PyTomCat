"""Research-only photo markers, selection, and local file checks."""
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    from scripts.lm_photo_output import choose_labeled_photo, split_generated_photo_tokens
except ImportError:
    from lm_photo_output import choose_labeled_photo, split_generated_photo_tokens


class PhotoOutputTests(unittest.TestCase):
    def setUp(self):
        self.tok = SimpleNamespace(protected={"eraser", "ford f-150", "toothless"},
                                   vocab=["fat", "<photo>", "▁eraser", "▁ford f-150", "<eom>"])

    def test_extracts_cat_tokens_after_text_and_stops_at_eom(self):
        text, photos = split_generated_photo_tokens(self.tok, [0, 1, 2, 3, 4, 1, 2])
        self.assertEqual(text, ["fat"])
        self.assertEqual(photos, [("eraser", "ford f-150")])

    def test_unknown_and_generic_markers_cannot_create_photo(self):
        text, photos = split_generated_photo_tokens(self.tok, ["hi", "<photo>", "▁not-a-cat", "<img>", "<eom>"])
        self.assertEqual(text, ["hi", "▁not-a-cat"])
        self.assertEqual(photos, [])
        with self.assertRaises(ValueError):
            split_generated_photo_tokens(self.tok, [-1])

    def test_chooses_only_existing_labeled_safe_photos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "123.jpg").write_bytes(b"fixture")
            (root / "456.png").write_bytes(b"fixture")
            by_cat = {"eraser": ["123", "456", "missing", "../escape"], "toothless": ["456"]}
            self.assertEqual(choose_labeled_photo(("eraser", "toothless"), by_cat, root, random.Random(0)), root / "456.png")
            self.assertIsNone(choose_labeled_photo(("eraser", "unknown"), by_cat, root, random.Random(0)))
            self.assertIsNone(choose_labeled_photo(("unknown",), by_cat, root, random.Random(0)))
            self.assertIsNone(choose_labeled_photo((), by_cat, root, random.Random(0)))


if __name__ == "__main__":
    unittest.main()
