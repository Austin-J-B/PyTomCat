import random
import unittest

import torch

import lm_sample
import lm_train
import pretrain_ccc_causal as pilot


def tiny(variant="modern", untied=False, loops=1):
    torch.manual_seed(0)
    cfg = pilot.CausalConfig(vocab_size=50, width=32, heads=4, layers=2, feedforward=64, max_length=24,
                             dropout=0.0, variant=variant, loops=loops)
    return lm_train.build_model(cfg, 0, untied_output=untied).eval()


class KVCacheTest(unittest.TestCase):
    def check(self, model):
        rng = random.Random(1)
        ids = [rng.randrange(1, 50) for _ in range(24)]
        # appends, a rewind (resampled message), window shifts (fit dropping old messages), reuse
        windows = [ids[:k] for k in range(1, 12)] + [ids[:8], ids[:9], ids[:24], ids[5:24], ids[5:15] + ids[:2], ids[:1]]
        cache = lm_sample.KVCache(model)
        with torch.inference_mode():
            for w in windows:
                full = model(torch.tensor([w]))[0, -1]
                torch.testing.assert_close(cache.logits(w), full, rtol=1e-4, atol=1e-4)

    def test_matches_full_forward_modern(self):
        self.check(tiny())

    def test_matches_full_forward_classic_positions(self):
        self.check(tiny("classic"))

    def test_matches_full_forward_untied_output(self):
        self.check(tiny(untied=True))

    def test_matches_full_forward_looped(self):
        self.check(tiny(loops=3))

    def test_prompt_rows_looped(self):
        model = tiny(loops=3)
        ids = [random.Random(2).randrange(1, 50) for _ in range(12)]
        with torch.inference_mode():
            rows = lm_sample.PromptRows(model, ids[:11], 2)
            stepped = rows.step(torch.tensor([ids[11], ids[11]]))
            torch.testing.assert_close(stepped[0], model(torch.tensor([ids]))[0, -1], rtol=1e-4, atol=1e-4)

    def test_generate_same_with_and_without_cache(self):
        class Tok:
            vocab = ["<pad>", "<bos>", "<eos>", "<eom>", "<re>", "<s1>", "<s2>"] + [f"w{i}" for i in range(43)]
            id = {t: i for i, t in enumerate(vocab)}

            def decode(self, tokens):
                return " ".join(tokens)
        model = tiny()
        prefix = ["<bos>", "<s1>", "w1", "w2", "<eom>", "<s2>"]
        runs = [lm_sample.generate(model, Tok(), prefix, torch.device("cpu"), 2, 20, 1.0, 0.95, [0],
                                   torch.Generator().manual_seed(3), use_cache=use) for use in (True, False)]
        self.assertEqual(runs[0], runs[1])


class Tok:
    vocab = ["<pad>", "<bos>", "<eos>", "<eom>", "<re>", "<s1>", "<s2>"] + [f"w{i}" for i in range(43)]
    id = {t: i for i, t in enumerate(vocab)}

    def decode(self, tokens):
        return " ".join(tokens)


class BatchedRepliesTest(unittest.TestCase):
    prefix = ["<bos>", "<s1>", "w1", "w2", "<eom>", "<s2>", "<re>", "<s1>"]

    def test_greedy_batch_rows_match_single_generate(self):
        model = tiny()
        single = lm_sample.generate(model, Tok(), self.prefix, torch.device("cpu"), 1, 10, 1e-4, 0.5, [0],
                                    torch.Generator().manual_seed(0))
        batch = lm_sample.generate_replies(model, Tok(), self.prefix, 3, 10, 1e-4, 0.5, [0],
                                           torch.Generator().manual_seed(0))
        expected = single if single and single[-1] == "<eom>" else None
        self.assertEqual(batch, [expected] * 3)

    def test_rows_differ_and_never_use_layout_tokens(self):
        model = tiny()
        replies = lm_sample.generate_replies(model, Tok(), self.prefix, 16, 12, 1.5, 1.0, [0],
                                             torch.Generator().manual_seed(1))
        kept = [r for r in replies if r is not None]
        self.assertGreater(len({tuple(r) for r in kept}), 1)
        for r in kept:
            self.assertEqual(r[-1], "<eom>")
            self.assertFalse({"<s1>", "<s2>", "<re>", "<eos>", "<pad>"} & set(r))


class SteeredRepliesTest(unittest.TestCase):
    prefix = ["<bos>", "w9", "<s1>", "w1", "<eom>", "<s2>", "w2", "<eom>", "<s1>", "w3", "<eom>", "<s2>"]

    def test_one_view_no_contrast_matches_generate_replies(self):
        model = tiny()
        plain = lm_sample.generate_replies(model, Tok(), self.prefix, 6, 8, 1.0, 0.9, [0],
                                           torch.Generator().manual_seed(4))
        steered = lm_sample.generate_replies_steered(model, Tok(), self.prefix, 6, 8, 1.0, 0.9, [0],
                                                     torch.Generator().manual_seed(4))
        self.assertEqual(plain, steered)

    def test_views_and_contrast_keep_the_rules(self):
        model = tiny()
        views = lm_sample.context_views(self.prefix, keep=(None, 1))
        self.assertEqual(views, [self.prefix, ["<bos>", "w9", "<s1>", "w3", "<eom>", "<s2>"]])
        self.assertEqual(lm_sample.bare_prefix(self.prefix), ["<bos>", "w9", "<s2>"])
        few_words = [0] + [Tok.id[f"w{i}"] for i in range(4, 43)]  # small vocabulary so rows reach <eom>
        replies = lm_sample.generate_replies_steered(model, Tok(), self.prefix, 16, 10, 1.2, 0.95, few_words,
                                                     torch.Generator().manual_seed(5), views=views, contrast=0.5)
        kept = [r for r in replies if r is not None]
        self.assertTrue(kept)
        for r in kept:
            self.assertEqual(r[-1], "<eom>")
            self.assertFalse({"<s1>", "<s2>", "<re>", "<eos>", "<pad>"} & set(r))


if __name__ == "__main__":
    unittest.main()
