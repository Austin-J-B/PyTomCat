"""Nerman architecture options (2026-11-25): split Q/K/V, grouped-query attention, QK-norm, z-loss, AdamW rate scale;
(2026-11-26) logit soft-cap, value residual, U-net skips, per-head attention gate, WSD schedule.

Old configs must build the same modules (checkpoints keep loading), and every attention path outside the model's own
forward (KV-cache sampling, cached scoring, LLM2Vec, head probes) must give the model's own outputs.
"""
import random
import unittest
from dataclasses import replace

import torch

import ccc_causal_cached
import lm_interp_heads
import lm_llm2vec
import lm_muon
import lm_reply_judge
import lm_sample
import lm_train
import pretrain_ccc_causal as pilot

BASE = pilot.CausalConfig(vocab_size=50, width=32, heads=4, layers=2, feedforward=64, max_length=24, dropout=0.0,
                          variant="modern")
NERMAN = replace(BASE, kv_heads=2, qk_norm=True)
FULL = replace(NERMAN, layers=5, logit_softcap=30.0, value_residual=True, unet_skips=True, head_gate=True,
               single_scale_norm=True, embed_proj=True)


def build(cfg, seed=0):
    torch.manual_seed(seed)
    return lm_train.build_model(cfg, 0).eval()


def ids(n, seed=1):
    rng = random.Random(seed)
    return torch.tensor([[rng.randrange(1, 50) for _ in range(n)]])


class ConfigCompatTest(unittest.TestCase):
    def test_default_config_keeps_fused_qkv_and_state_dict_keys(self):
        model = build(BASE)
        keys = set(model.state_dict())
        self.assertIn("blocks.0.qkv.weight", keys)
        self.assertFalse(any(k.split(".")[2] in {"q", "k", "v", "q_norm", "k_norm"} for k in keys if k.startswith("blocks.")))

    def test_old_checkpoint_dict_loads(self):
        """A config dict saved before these fields existed builds and loads its weights."""
        old = build(BASE)
        saved = {k: v for k, v in pilot.asdict(BASE).items() if k not in {"kv_heads", "split_qkv", "qk_norm", *pilot.NERMAN_ARCH}}
        new = lm_train.build_model(pilot.CausalConfig(**saved), 0).eval()
        new.load_state_dict(old.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(new(ids(10)), old(ids(10)))

    def test_settings_config_omits_new_fields_at_default(self):
        self.assertNotIn("kv_heads", lm_train.settings_config(BASE))
        self.assertEqual(lm_train.settings_config(NERMAN)["kv_heads"], 2)
        self.assertTrue(lm_train.settings_config(NERMAN)["qk_norm"])

    def test_kv_heads_must_divide_heads(self):
        with self.assertRaises(ValueError):
            build(replace(BASE, kv_heads=3))

    def test_parameter_counts(self):
        head = BASE.width // BASE.heads
        fused = sum(p.numel() for p in build(BASE).parameters())
        gqa = sum(p.numel() for p in build(replace(BASE, kv_heads=2)).parameters())
        # Each layer drops 2 x (heads - kv_heads) x head x width key/value weights.
        self.assertEqual(fused - gqa, BASE.layers * 2 * (BASE.heads - 2) * head * BASE.width)


class EquivalenceTest(unittest.TestCase):
    def test_split_qkv_equals_fused(self):
        fused = build(BASE)
        split = build(replace(BASE, split_qkv=True), seed=5)
        state = {}
        for k, v in fused.state_dict().items():
            if k.endswith("qkv.weight"):
                q, kk, vv = v.chunk(3, dim=0)
                stem = k[:-len("qkv.weight")]
                state.update({stem + "q.weight": q, stem + "k.weight": kk, stem + "v.weight": vv})
            else:
                state[k] = v
        split.load_state_dict(state)
        with torch.no_grad():
            torch.testing.assert_close(split(ids(12)), fused(ids(12)), rtol=1e-5, atol=1e-5)

    def test_gqa_equals_mha_with_repeated_kv_heads(self):
        """Key/value head j serves query heads j*g .. j*g+g-1: an MHA model with each shared head copied g times
        computes the same function."""
        gqa = build(replace(BASE, kv_heads=2))
        mha = build(replace(BASE, split_qkv=True), seed=7)
        head, g = BASE.width // BASE.heads, BASE.heads // 2
        state = {}
        for k, v in gqa.state_dict().items():
            if k.endswith((".k.weight", ".v.weight")):
                state[k] = v.view(2, head, BASE.width).repeat_interleave(g, dim=0).reshape(BASE.width, BASE.width)
            else:
                state[k] = v
        mha.load_state_dict(state)
        with torch.no_grad():
            torch.testing.assert_close(mha(ids(12)), gqa(ids(12)), rtol=1e-5, atol=1e-5)

    def test_qk_norm_changes_output_and_starts_at_unit_gain(self):
        plain, normed = build(replace(BASE, split_qkv=True)), build(replace(BASE, split_qkv=True, qk_norm=True))
        normed.load_state_dict({**plain.state_dict(), **{k: v for k, v in normed.state_dict().items() if "_norm" in k}})
        self.assertTrue(all(torch.equal(v, torch.ones_like(v)) for k, v in normed.state_dict().items() if "_norm" in k))
        with torch.no_grad():
            self.assertFalse(torch.allclose(plain(ids(12)), normed(ids(12))))

    def test_pack_isolate_with_gqa(self):
        model = build(NERMAN)
        a, b = ids(7, 2), ids(9, 3)
        packed = torch.cat([a, b], dim=1)
        segments = torch.tensor([[0] * 7 + [1] * 9])
        with torch.no_grad():
            out = model(packed, segments)
            torch.testing.assert_close(out[:, :7], model(a), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(out[:, 7:], model(b), rtol=1e-5, atol=1e-5)


class AttentionPathsTest(unittest.TestCase):
    """Every hand-written attention path against model.forward, for a GQA + QK-norm model."""

    def setUp(self):
        self.model = build(NERMAN)

    def test_kv_cache(self):
        rng = random.Random(1)
        row = [rng.randrange(1, 50) for _ in range(24)]
        windows = [row[:k] for k in range(1, 12)] + [row[:8], row[:24], row[5:24], row[5:15] + row[:2]]
        cache = lm_sample.KVCache(self.model)
        with torch.inference_mode():
            for w in windows:
                torch.testing.assert_close(cache.logits(w), self.model(torch.tensor([w]))[0, -1], rtol=1e-4, atol=1e-4)

    def test_prompt_rows(self):
        row = ids(12)[0].tolist()
        with torch.inference_mode():
            rows = lm_sample.PromptRows(self.model, row[:11], 2)
            stepped = rows.step(torch.tensor([row[11], row[11]]))
            torch.testing.assert_close(stepped[1], self.model(torch.tensor([row]))[0, -1], rtol=1e-4, atol=1e-4)

    def test_ccc_causal_cached(self):
        x = ids(10)
        with torch.inference_mode():
            logits, cache = ccc_causal_cached.infer(self.model, x[:, :9])
            torch.testing.assert_close(logits, self.model(x[:, :9]), rtol=1e-4, atol=1e-4)
            step, _ = ccc_causal_cached.infer(self.model, x[:, 9:], cache)
            torch.testing.assert_close(step[:, -1], self.model(x)[:, -1], rtol=1e-4, atol=1e-4)

    def test_llm2vec_states_and_block_forward(self):
        x = ids(10)
        with torch.no_grad():
            last = lm_llm2vec.states(self.model, x)[len(self.model.blocks)]
            logits = torch.nn.functional.linear(last, self.model.token.weight, self.model.bias)
            torch.testing.assert_close(logits, self.model(x), rtol=1e-4, atol=1e-4)
            # The bidirectional block (its own attention code) under a causal mask is the model's block.
            h = self.model.token(x)
            factors = (self.model.rope_cosine[:10], self.model.rope_sine[:10])
            causal = torch.ones(10, 10, dtype=torch.bool).tril()[None, None]
            block = self.model.blocks[0]
            torch.testing.assert_close(lm_llm2vec.block_forward(block, h, factors, causal), block(h, factors),
                                       rtol=1e-5, atol=1e-5)

    def test_interp_heads_forward(self):
        x = ids(10)
        with torch.no_grad():
            out = lm_interp_heads.forward_hooked(self.model, x)
            out = out[0] if isinstance(out, tuple) else out
            torch.testing.assert_close(out, self.model(x), rtol=1e-4, atol=1e-4)


class FullArchTest(unittest.TestCase):
    """The 2026-11-26 options together: every attention path that supports them matches model.forward, the rest
    refuse the model instead of running it wrong."""

    def setUp(self):
        self.model = build(FULL)
        with torch.no_grad():  # move the learned mixing weights off their starting values so they matter
            for block in self.model.blocks[1:]:
                block.v_mix.copy_(torch.tensor([.7, .4]))
            self.model.skip_weights.copy_(torch.tensor([.3, 1.5]))

    def test_shapes_and_options_matter(self):
        self.assertIsNone(self.model.blocks[0].v_mix)
        self.assertEqual(self.model.skip_weights.shape, (FULL.layers // 2,))
        self.assertEqual(self.model.blocks[0].head_gate.weight.shape, (FULL.heads, FULL.width))
        x = ids(12)
        with torch.no_grad():
            out = self.model(x)
            self.assertLessEqual(out.abs().max().item(), 30.0)
            with torch.no_grad():  # move the outlier-safe parts off their starting values too
                self.model.norm.weight.fill_(1.7)
                self.model.embed_out.weight.mul_(1.3)
            out = self.model(x)
            for name in pilot.NERMAN_ARCH:
                off = build(replace(FULL, **{name: type(getattr(FULL, name))()}))
                mine = off.state_dict()
                off.load_state_dict({k: v for k, v in self.model.state_dict().items()
                                     if k in mine and mine[k].shape == v.shape}, strict=False)
                self.assertFalse(torch.allclose(off(x), out), name)

    def test_kv_cache_and_prompt_rows(self):
        rng = random.Random(1)
        row = [rng.randrange(1, 50) for _ in range(24)]
        cache = lm_sample.KVCache(self.model)
        with torch.inference_mode():
            for w in [row[:k] for k in range(1, 12)] + [row[:8], row[:24], row[5:24], row[5:15] + row[:2]]:
                torch.testing.assert_close(cache.logits(w), self.model(torch.tensor([w]))[0, -1], rtol=1e-4, atol=1e-4)
            rows = lm_sample.PromptRows(self.model, row[:11], 2)
            stepped = rows.step(torch.tensor([row[11], row[11]]))
            torch.testing.assert_close(stepped[1], self.model(torch.tensor([row[:12]]))[0, -1], rtol=1e-4, atol=1e-4)

    def test_pack_isolate(self):
        a, b = ids(7, 2), ids(9, 3)
        with torch.no_grad():
            out = self.model(torch.cat([a, b], dim=1), torch.tensor([[0] * 7 + [1] * 9]))
            torch.testing.assert_close(out[:, :7], self.model(a), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(out[:, 7:], self.model(b), rtol=1e-5, atol=1e-5)

    def test_llm2vec_states(self):
        x = ids(10)
        with torch.no_grad():
            states = lm_llm2vec.states(self.model, x, layers=[2, FULL.layers])
            last = torch.nn.functional.linear(self.model.embed_out(states[FULL.layers]), self.model.token.weight,
                                              self.model.bias)
            torch.testing.assert_close(30.0 * torch.tanh(last / 30.0), self.model(x), rtol=1e-4, atol=1e-4)
            keep = torch.ones_like(x, dtype=torch.bool)
            both = lm_llm2vec.states(self.model, x, keep, bidirectional=True)[FULL.layers]
            self.assertEqual(both.shape, states[FULL.layers].shape)
            self.assertFalse(torch.allclose(both, states[FULL.layers]))  # later tokens now seen

    def test_unported_paths_refuse(self):
        x = ids(10)
        with self.assertRaises(SystemExit):
            ccc_causal_cached.infer(self.model, x)
        with self.assertRaises(SystemExit):
            lm_interp_heads.forward_hooked(self.model, x)

    def test_untied_head_softcaps(self):
        model = lm_train.build_model(FULL, 0, untied_output=True).eval()
        with torch.no_grad():
            self.assertLessEqual(model(ids(10)).abs().max().item(), 30.0)

    def test_gates_get_adamw_without_decay(self):
        opt, _, _ = lm_muon.build(self.model, list(self.model.parameters()), 1e-2, 0.1)
        names = {id(p): n for n, p in self.model.named_parameters()}
        groups = [{names[id(p)] for p in g["params"]} for g in opt.param_groups]
        gates = next(g for g, group in zip(groups, opt.param_groups) if group["weight_decay"] == 0.0)
        self.assertIn("blocks.0.head_gate.weight", gates)
        self.assertIn("blocks.1.v_mix", gates)
        self.assertIn("skip_weights", gates)
        self.assertNotIn("blocks.0.head_gate.weight", groups[0])  # not Muon

    def test_outlier_safe_parts(self):
        fresh = build(FULL)
        self.assertEqual(fresh.blocks[0].norm1.weight.shape, (1,))
        self.assertEqual(fresh.norm.weight.shape, (1,))
        self.assertEqual(fresh.blocks[0].q_norm.weight.shape, (FULL.width // FULL.heads,))  # QK-norm per channel
        eye = torch.eye(FULL.width)
        for proj in (fresh.embed_in, fresh.embed_out):
            torch.testing.assert_close(proj.weight @ proj.weight.T, eye, rtol=1e-4, atol=1e-4)
        # A single gain of 1 is plain RMSNorm with all-ones gains.
        x = torch.randn(2, 3, FULL.width)
        torch.testing.assert_close(pilot.RMSNorm(FULL.width, single_scale=True)(x), pilot.RMSNorm(FULL.width)(x))
        opt, _, _ = lm_muon.build(fresh, list(fresh.parameters()), 1e-2, 0.1)
        names = {id(p): n for n, p in fresh.named_parameters()}
        groups = [{names[id(p)] for p in g["params"]} for g in opt.param_groups]
        self.assertIn("embed_in.weight", groups[0])  # Muon
        self.assertIn("embed_out.weight", groups[0])
        self.assertNotIn("token.weight", groups[0])
        no_decay = next(g for g, group in zip(groups, opt.param_groups) if group["weight_decay"] == 0.0)
        self.assertIn("blocks.0.norm1.weight", no_decay)
        self.assertIn("norm.weight", no_decay)

    def test_reply_judge_hidden_states(self):
        x = ids(10)
        with torch.no_grad():
            h = lm_reply_judge.hidden_states(self.model, x)
            logits = torch.nn.functional.linear(self.model.embed_out(h), self.model.token.weight, self.model.bias)
            torch.testing.assert_close(30.0 * torch.tanh(logits / 30.0), self.model(x), rtol=1e-4, atol=1e-4)

    def test_looped_models_refused(self):
        with self.assertRaises(ValueError):
            build(replace(FULL, loops=2))


class WsdScheduleTest(unittest.TestCase):
    def test_warmup_flat_then_linear_cooldown(self):
        rate = lambda step: lm_train.learning_rate_for_step(1.0, step, 2, "wsd", 10, 0.0, 0.2)
        self.assertEqual([rate(s) for s in (1, 2)], [0.5, 1.0])
        self.assertEqual([rate(s) for s in range(3, 9)], [1.0] * 6)  # cooldown is the last 2 of 10 updates
        self.assertAlmostEqual(rate(9), 0.5)
        self.assertEqual(rate(10), 0.0)
        self.assertEqual(rate(15), 0.0)  # stays at the floor past the plan

    def test_floor_ratio(self):
        self.assertAlmostEqual(lm_train.learning_rate_for_step(2.0, 10, 0, "wsd", 10, 0.1, 0.5), 0.2)

    def test_full_cooldown_share(self):
        rate = lambda step: lm_train.learning_rate_for_step(1.0, step, 0, "wsd", 4, 0.0, 1.0)
        self.assertEqual([rate(s) for s in range(1, 5)], [0.75, 0.5, 0.25, 0.0])


class TrainingTermsTest(unittest.TestCase):
    def test_z_loss_term(self):
        logits = torch.randn(2, 5, 7)
        y = torch.tensor([[1, 2, -100, 3, 4], [-100, -100, 1, 1, 1]])
        z = torch.logsumexp(logits, -1)
        want = z[y != -100].square().mean()
        torch.testing.assert_close(lm_train.z_loss_term(logits, y), want)

    def test_muon_groups_and_adam_scale(self):
        model = build(NERMAN)
        trainable = list(model.parameters())
        opt, muon, adam = lm_muon.build(model, trainable, 1e-2, 0.0, adam_lr_scale=0.0)
        names = {id(p): n for n, p in model.named_parameters()}
        muon_names = {names[id(p)] for p in opt.param_groups[0]["params"]}
        self.assertIn("blocks.0.q.weight", muon_names)
        self.assertIn("blocks.0.k.weight", muon_names)
        self.assertNotIn("blocks.0.q_norm.weight", muon_names)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        model.train()
        model(ids(10)).square().mean().backward()
        opt.step()
        after = dict(model.named_parameters())
        self.assertTrue(torch.equal(before["token.weight"], after["token.weight"]))  # AdamW group at scale 0
        self.assertFalse(torch.equal(before["blocks.0.q.weight"], after["blocks.0.q.weight"]))


if __name__ == "__main__":
    unittest.main()
