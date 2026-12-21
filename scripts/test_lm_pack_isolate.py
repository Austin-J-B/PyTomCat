import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_train as lm
import pretrain_ccc_causal as pilot

VOCAB = 40


def make_model(cls, variant, seed=0):
    """Tiny model with dropout 0 and non-trivial weights, so a wrong mask changes the logits visibly."""
    torch.manual_seed(seed)
    cfg = pilot.CausalConfig(vocab_size=VOCAB, width=16, heads=2, layers=2, feedforward=24, max_length=32,
                             dropout=0.0, variant=variant)
    model = lm.build_model(cfg, 0, untied_output=cls is lm.UntiedCausalLM)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0., .5)
    return model.eval()


def ids_of(*values):
    return torch.tensor([list(values)], dtype=torch.long)


def random_ids(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(1, VOCAB, (n,), generator=gen)


class PackIsolateModelTests(unittest.TestCase):
    def check_packed_equals_alone(self, cls, variant):
        model = make_model(cls, variant)
        a, b = random_ids(5, 1), random_ids(7, 2)
        packed = torch.cat([a, b])[None]
        segments = torch.tensor([[0] * 5 + [1] * 7])
        with torch.no_grad():
            both = model(packed, segments)[0]
            alone_a = model(a[None])[0]
            alone_b = model(b[None])[0]
            unisolated = model(packed)[0]
        self.assertTrue(torch.allclose(both[:5], alone_a, atol=1e-5))
        self.assertTrue(torch.allclose(both[5:], alone_b, atol=1e-5))
        # Without segments the second piece does see the first, so the logits for B must differ.
        self.assertGreater((unisolated[5:] - alone_b).abs().max().item(), 1e-3)

    def test_packed_pieces_match_alone_modern(self):
        self.check_packed_equals_alone(pilot.CausalLM, 'modern')

    def test_packed_pieces_match_alone_classic(self):
        self.check_packed_equals_alone(pilot.CausalLM, 'classic')

    def test_untied_packed_pieces_match_alone_both_variants(self):
        for variant in ('modern', 'classic'):
            with self.subTest(variant=variant):
                self.check_packed_equals_alone(lm.UntiedCausalLM, variant)

    def test_one_segment_is_plain_causal(self):
        for cls in (pilot.CausalLM, lm.UntiedCausalLM):
            for variant in ('modern', 'classic'):
                with self.subTest(cls=cls.__name__, variant=variant):
                    model = make_model(cls, variant)
                    ids = random_ids(9, 3)[None]
                    with torch.no_grad():
                        plain = model(ids)
                        one = model(ids, segments=torch.zeros_like(ids))
                    self.assertTrue(torch.allclose(plain, one, atol=1e-5))

    def test_padding_segment_gives_finite_logits_and_leaves_real_positions_alone(self):
        for variant in ('modern', 'classic'):
            with self.subTest(variant=variant):
                model = make_model(pilot.CausalLM, variant)
                a, b, c = random_ids(4, 4), random_ids(5, 5), random_ids(6, 6)
                row0 = torch.cat([a, b])
                row1 = torch.cat([c, torch.zeros(3, dtype=torch.long)])  # right padding with the PAD id
                ids = torch.stack([row0, row1])
                segments = torch.tensor([[0] * 4 + [1] * 5, [0] * 6 + [-1] * 3])
                with torch.no_grad():
                    logits = model(ids, segments)
                    alone_row0 = model(row0[None], torch.tensor([[0] * 4 + [1] * 5]))[0]
                    alone_c = model(c[None])[0]
                self.assertTrue(torch.isfinite(logits).all())
                self.assertTrue(torch.allclose(logits[0], alone_row0, atol=1e-5))
                self.assertTrue(torch.allclose(logits[1, :6], alone_c, atol=1e-5))

    def test_context_limit_still_enforced_with_segments(self):
        model = make_model(pilot.CausalLM, 'classic')
        ids = torch.ones(1, 33, dtype=torch.long)
        with self.assertRaises(ValueError):
            model(ids, torch.zeros_like(ids))


class SegmentIdsTests(unittest.TestCase):
    def test_single_piece_is_all_zero_and_drops_last_token(self):
        self.assertEqual(lm.segment_ids([5], 4), [0, 0, 0, 0])

    def test_three_pieces_label_each_input_position(self):
        # row has 9 tokens; inputs are the first 8
        self.assertEqual(lm.segment_ids([2, 3, 4], 8), [0, 0, 1, 1, 1, 2, 2, 2])

    def test_last_piece_of_length_one_is_not_an_input(self):
        self.assertEqual(lm.segment_ids([3, 1], 3), [0, 0, 0])

    def test_padding_past_the_inputs_is_minus_one(self):
        self.assertEqual(lm.segment_ids([2, 3], 7), [0, 0, 1, 1, -1, -1, -1])


class PackSegmentsTests(unittest.TestCase):
    def test_segments_follow_packed_rows_and_pad_to_batch_length(self):
        rows = [list(range(1, 13)), list(range(1, 5))]  # row 0: pieces 5 + 7; row 1: one piece of 4
        seg = lm.pack_segments(rows, {0: [5, 7]}, 14, torch.device('cpu'))
        self.assertEqual(seg.dtype, torch.long)
        self.assertEqual(seg.tolist(), [[0] * 5 + [1] * 6 + [-1] * 3, [0] * 3 + [-1] * 11])

    def test_packed_batch_matches_pieces_alone_through_make_batch(self):
        for variant in ('modern', 'classic'):
            with self.subTest(variant=variant):
                model = make_model(lm.UntiedCausalLM, variant)
                a, b = random_ids(5, 7).tolist(), random_ids(7, 8).tolist()
                rows = [a + b, random_ids(3, 9).tolist() + [0]]  # second row is an unpacked 4-token row
                x, _ = lm.make_batch(rows, 0, torch.device('cpu'))
                seg = lm.pack_segments(rows, {0: [5, 7]}, x.shape[1], torch.device('cpu'))
                with torch.no_grad():
                    logits = model(x, seg)
                # x = row[:-1] holds all 5 tokens of piece a and the first 6 of piece b (b's last token is a target only).
                alone_a = model(torch.tensor([a]))[0]
                alone_b = model(torch.tensor([b[:-1]]))[0]
                self.assertTrue(torch.allclose(logits[0, :5], alone_a, atol=1e-5))
                self.assertTrue(torch.allclose(logits[0, 5:11], alone_b, atol=1e-5))


if __name__ == '__main__':
    unittest.main()
