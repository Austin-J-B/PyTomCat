"""Unit tests for the interpretability script. Tiny random model and fake token ids; no GPU, no corpus."""
import unittest

import numpy as np
import torch

import lm_interp_heads as ih
import lm_train as lm
import pretrain_ccc_causal as pilot

PAD, RE, EOM = 0, 12, 13
SLOTS = {10: 1, 11: 2, 14: 3}  # token id -> speaker number
INFO = {"slot_num": SLOTS, "re": RE, "eom": EOM}

# header [1, 2, 3]; msg0 by 1 "20 21"; msg1 by 2 "22"; msg2 by 1 replying to 2 "23";
# msg3 by 2 "24". Message 2 replies to speaker 2, whose latest message is msg1 (the immediately
# preceding one), so it gets no older-reply target.
ROW = [1, 2, 3, 10, 20, 21, EOM, 11, 22, EOM, 10, RE, 11, 23, EOM, 11, 24, EOM]

# msg0 by 1 "20", msg1 by 2 "22", msg2 by 3 "23", msg3 by 2 replying to 1 "24".
# Speaker 1's latest message before msg3 is msg0, two back, so it is a valid target.
OLDER_REPLY = [1, 2, 3, 10, 20, EOM, 11, 22, EOM, 14, 23, EOM, 11, RE, 10, 24, EOM]


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = pilot.CausalConfig(vocab_size=50, width=16, heads=2, layers=2, feedforward=32,
                             max_length=32, dropout=0.0, variant="modern")
    model = lm.build_model(cfg, PAD).eval()
    with torch.no_grad():  # larger weights so outputs are not near-uniform
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model


class MessageStructureTests(unittest.TestCase):
    def test_spans_are_openers_to_eom(self):
        self.assertEqual(ih.message_spans(ROW, INFO), [(3, 6), (7, 9), (10, 14), (15, 17)])

    def test_reply_target_slot_is_not_an_opener(self):
        openers = [o for o, _ in ih.message_spans(ROW, INFO)]
        self.assertNotIn(11, openers)  # the replied-to slot after <re> (index 12)
        self.assertNotIn(12, openers)

    def test_message_index_and_no_target_for_immediate_predecessor(self):
        st = ih.window_struct(ROW, 0, INFO)
        self.assertEqual(st["msg"][0], -1)  # header
        self.assertEqual(st["msg"][3], 0)
        self.assertEqual(st["msg"][10], 2)
        self.assertEqual(st["spk"][10], 1)
        self.assertEqual(st["rq"][10], -1)  # latest speaker-2 message is msg1, the one before
        self.assertEqual(st["rq"][15], -1)  # msg3 is not a reply

    def test_reply_points_at_older_message_of_replied_speaker(self):
        st = ih.window_struct(OLDER_REPLY, 0, INFO)
        self.assertEqual(st["rq"][13], 0)
        self.assertEqual(st["rlen"][13], 3)  # message 0 is opener, text, eom
        self.assertEqual(st["told"][13], 6)  # messages 0 and 1 (indices <= m-2 = 1)
        self.assertEqual(st["rq"][9], -1)  # message 2 is not a reply

    def test_continuation_window_has_orphan_not_header(self):
        cont = [22, 13, 10, 20, EOM]  # starts mid-message, no header
        st = ih.window_struct(cont, 256, INFO)
        self.assertEqual(st["msg"][0], -2)
        self.assertEqual(st["msg"][1], -2)
        self.assertEqual(st["msg"][2], 0)
        self.assertFalse(st["w0"])


class CategoryTests(unittest.TestCase):
    def test_categories_partition_causal_keys_for_queries(self):
        msg = torch.tensor([[-1, -1, 0, 0, 0, 1, 1, 2, 2, 3, -9]])
        same, prev, header, older = ih.category_masks(msg)
        total = same.int() + prev.int() + header.int() + older.int()
        n = msg.shape[1]
        causal = torch.ones(n, n, dtype=torch.bool).tril()
        for q in range(n):
            if msg[0, q] < 0:
                self.assertEqual(int(total[0, q].sum()), 0)
                continue
            keys = causal[q] & (msg[0] != -9)
            self.assertTrue(bool((total[0, q][keys] == 1).all()), q)  # each causal key in exactly one
            self.assertTrue(bool((total[0, q] <= 1).all()), q)  # disjoint everywhere

    def test_previous_message_is_only_the_one_before(self):
        msg = torch.tensor([[0, 0, 1, 1, 2, 2]])
        _, prev, _, older = ih.category_masks(msg)
        self.assertTrue(bool(prev[0, 4, 2]) and bool(prev[0, 4, 3]))
        self.assertFalse(bool(prev[0, 4, 1]))
        self.assertTrue(bool(older[0, 4, 0]) and bool(older[0, 4, 1]))
        self.assertFalse(bool(older[0, 4, 2]))


class TruncationTests(unittest.TestCase):
    def test_truncated_sequence_is_header_plus_message(self):
        st = ih.window_struct(ROW, 0, INFO)
        rows, ignores, targets = ih.truncations([ROW], [set()], [st], INFO, 256)
        h = st["first"]
        self.assertEqual(len(rows), len(st["spans"]))
        for k, (o, e) in enumerate(st["spans"]):
            self.assertEqual(rows[k][:h], ROW[:h])
            self.assertEqual(rows[k][h:], ROW[o:e + 1])
        for w, p, k, q in targets:
            self.assertEqual(rows[k][q], ROW[p])

    def test_masked_positions_are_not_targets(self):
        st = ih.window_struct(ROW, 0, INFO)
        rows, ignores, targets = ih.truncations([ROW], [{8, 9}], [st], INFO, 256)
        scored_p = {p for _, p, _, _ in targets}
        self.assertNotIn(8, scored_p)
        self.assertNotIn(9, scored_p)
        self.assertIn(7, scored_p)

    def test_context_benefit_is_truncated_minus_full(self):
        st = ih.window_struct(ROW, 0, INFO)
        full = [np.zeros(len(ROW) - 1)]
        trunc = [np.zeros(len(ROW) - 1) for _ in range(len(st["spans"]))]
        full[0][:] = 1.0
        for k in range(len(trunc)):
            trunc[k][:] = 2.5
        _, _, targets = ih.truncations([ROW], [set()], [st], INFO, 256)
        self.assertAlmostEqual(ih.context_benefit(full, trunc, targets), 1.5)


class HookTests(unittest.TestCase):
    def test_hooked_logits_match_model(self):
        model = tiny_model()
        x = torch.randint(1, 50, (3, 19))
        self.assertLess((ih.forward_hooked(model, x) - model(x)).abs().max().item(), 1e-5)

    def test_hooked_loss_matches_unhooked_loss(self):
        model = tiny_model()
        rows = [torch.randint(1, 50, (20,)).tolist() for _ in range(3)]
        skips = [set(), {5}, {2, 3}]
        loss_plain = ih.unhooked_loss(model, rows, skips, PAD, "cpu", 2)
        nlls = ih.nll_pass(model, rows, skips, PAD, "cpu", 2)
        scored = [ih.scored_mask(r, s) for r, s in zip(rows, skips)]
        self.assertLess(abs(ih.masked_loss(nlls, scored) - loss_plain), 1e-5)

    def test_knocking_all_heads_of_a_layer_equals_attention_off(self):
        model = tiny_model(1)
        x = torch.randint(1, 50, (2, 12))
        by_heads = ih.forward_hooked(model, x, {"heads": {(0, 0), (0, 1)}})
        by_attn = ih.forward_hooked(model, x, {"attn": {0}})
        self.assertLess((by_heads - by_attn).abs().max().item(), 1e-6)

    def test_knockouts_change_the_output(self):
        model = tiny_model(2)
        x = torch.randint(1, 50, (2, 12))
        intact = ih.forward_hooked(model, x)
        self.assertGreater((ih.forward_hooked(model, x, {"ffn": {1}}) - intact).abs().max().item(), 1e-4)
        self.assertGreater((ih.forward_hooked(model, x, {"heads": {(1, 1)}}) - intact).abs().max().item(), 1e-6)

    def test_attention_stats_partition_all_queries(self):
        model = tiny_model(3)
        structs = [ih.window_struct(ROW, 0, INFO)]
        stats = ih.AttnStats(model.cfg.layers, model.cfg.heads, "cpu")
        ih.nll_pass(model, [ROW], [set()], PAD, "cpu", 1, on_attn=stats, structs=structs)
        total = sum(stats.sums[k] for k in ("same", "prev", "older", "header"))
        self.assertEqual(stats.queries, int(structs[0]["query"].sum()))
        self.assertTrue(torch.allclose(total / stats.queries, torch.ones_like(total), atol=1e-5))


class ProbeTests(unittest.TestCase):
    def test_probe_recovers_separable_labels(self):
        torch.manual_seed(0)
        centers = torch.randn(8, 16) * 3
        ytr = torch.randint(0, 8, (800,))
        yte = torch.randint(0, 8, (400,))
        xtr = centers[ytr] + torch.randn(800, 16) * 0.3
        xte = centers[yte] + torch.randn(400, 16) * 0.3
        out = ih.fit_probe(xtr, ytr, xte, yte)
        self.assertGreater(out["test_acc"], 0.95)
        self.assertLess(out["majority_test_acc"], 0.3)

    def test_majority_baseline_is_the_train_majority(self):
        ytr = torch.zeros(300, dtype=torch.long)
        ytr[:20] = 1
        yte = torch.cat([torch.zeros(150, dtype=torch.long), torch.ones(50, dtype=torch.long)])
        out = ih.fit_probe(torch.randn(300, 8), ytr, torch.randn(200, 8), yte)
        self.assertAlmostEqual(out["majority_test_acc"], 0.75)

    def test_sample_candidates_caps_and_sorts(self):
        rng = np.random.default_rng(0)
        cands = np.stack([np.arange(100)[::-1], np.zeros(100, int), np.zeros(100, int)], 1)
        out = ih.sample_candidates(cands, 10, rng)
        self.assertEqual(len(out), 10)
        self.assertTrue(np.all(np.diff(out[:, 0]) >= 0))


class ScoringTests(unittest.TestCase):
    def test_scored_mask_matches_trainer_ignore_convention(self):
        self.assertEqual(ih.scored_mask([1, 2, 3, 4], {2}).tolist(), [True, False, True])


if __name__ == "__main__":
    unittest.main()
