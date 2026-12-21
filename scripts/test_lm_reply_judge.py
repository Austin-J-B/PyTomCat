import unittest
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch

import lm_reply_judge as rj
import lm_train
import pretrain_ccc_causal as pilot


class FeatureTests(unittest.TestCase):
    def test_reply_only_features_match_full_vocabulary_forward(self):
        device = torch.device("cpu")
        tokenizer = SimpleNamespace(id={"<pad>": 0}, vocab=[str(i) for i in range(16)])
        item = {"re": 1, "year": 2026, "channel": "general", "speaker": 2}
        for variant in ("classic", "modern"):
            with self.subTest(variant=variant):
                cfg = pilot.CausalConfig(vocab_size=16, width=8, heads=2, layers=1,
                                         feedforward=16, max_length=12, dropout=0, variant=variant)
                model = lm_train.build_model(cfg, 0).eval()
                examples = [
                    {"ids": [1, 2, 3, 4, 5], "start": 3, "end": 4, "reply": [4, 5], "item": item},
                    {"ids": [1, 6, 4, 5, 7, 8], "start": 4, "end": 5, "reply": [7, 8], "item": item},
                ]

                def bare_encode(tokenizer, item, reply, limit):
                    return [1] + reply, 1, len(reply)

                expected = []
                with torch.inference_mode():
                    for example in examples:
                        values = []
                        for ids, start, end in ((example["ids"], example["start"], example["end"]),
                                                bare_encode(tokenizer, item, example["reply"], 12)):
                            tensor = torch.tensor([ids])
                            logits = model(tensor[:, :-1]).float()
                            logps = logits.log_softmax(-1).gather(2, tensor[:, 1:, None])[0, :, 0]
                            part = logps[start - 1:end]
                            values.append((part.sum().item(), len(part), part[-1].item()))
                        (lp, n, eom), (lp0, _, _) = values
                        expected.append([lp / n, lp0 / n, (lp - lp0) / n, eom, math.log(n)])
                with patch.object(rj, "encode", side_effect=bare_encode):
                    rj.fit_features(model, tokenizer, examples, device, 12, size=2)
                torch.testing.assert_close(torch.tensor([e["feat"] for e in examples]),
                                           torch.tensor(expected), atol=1e-6, rtol=1e-6)

    def test_feature_cache_checks_reference_and_inputs(self):
        tokenizer = SimpleNamespace(vocab=["pad", "one", "two"])
        example = {"ids": [1, 2], "start": 1, "end": 1, "reply": ["two"],
                   "item": {"year": 2026, "channel": "general", "speaker": 2, "re": 1}}

        def populate(ref, tokenizer, examples, device, limit, **kwargs):
            for row in examples:
                row["feat"] = [1.0] * rj.N_FEAT

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "features.pt"
            with patch.object(rj, "fit_features", side_effect=populate) as fit:
                rj.prepare_features(None, tokenizer, [dict(example)], torch.device("cpu"), 12, 2, path, "reference-a")
                cached = dict(example)
                rj.prepare_features(None, tokenizer, [cached], torch.device("cpu"), 12, 2, path, "reference-a")
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(cached["feat"], [1.0] * rj.N_FEAT)
                rj.prepare_features(None, tokenizer, [dict(example)], torch.device("cpu"), 12, 2, path, "reference-b")
                self.assertEqual(fit.call_count, 2)
                changed = {**example, "ids": [2, 2]}
                rj.prepare_features(None, tokenizer, [changed], torch.device("cpu"), 12, 2, path, "reference-b")
                self.assertEqual(fit.call_count, 3)


class DecisionMathTest(unittest.TestCase):
    def test_decision_matches_the_selftrain_rule(self):
        self.assertEqual(rj.decision([3, 3, 3]), "keep")
        self.assertEqual(rj.decision([3, 3, 2]), "keep")
        self.assertEqual(rj.decision([3, 2, 2]), "middle")
        self.assertEqual(rj.decision([3, 3, 1]), "middle")
        self.assertEqual(rj.decision([1, 0, 1]), "reject")

    def test_auc(self):
        self.assertEqual(rj.auc([3, 4], [1, 2]), 1.0)
        self.assertEqual(rj.auc([1, 2], [3, 4]), 0.0)
        self.assertEqual(rj.auc([2], [2]), 0.5)

    def test_thresholds_reproduce_the_llm_keep_share(self):
        examples = [{"source": "model", "decision": d, "mean": {"keep": 3, "middle": 2, "reject": 0}[d]}
                    for d in ["keep"] * 2 + ["middle"] * 3 + ["reject"] * 5]
        scores = [2.9, 2.8, 2.0, 1.9, 1.8, 0.5, 0.4, 0.3, 0.2, 0.1]
        keep_cut, reject_cut = rj.thresholds(scores, examples)
        self.assertEqual(sum(s >= keep_cut for s in scores), 2)
        self.assertEqual(sum(s <= reject_cut for s in scores), 5)
        report = rj.decision_report(scores, examples, (keep_cut, reject_cut))
        self.assertEqual(report["of_judge_kept_llm_keep"], 1.0)
        self.assertEqual(report["of_judge_rejected_llm_reject"], 1.0)


if __name__ == "__main__":
    unittest.main()
