import unittest
from unittest.mock import patch

import numpy as np
import torch

from cadbench import edit36 as e


class Edit36Tests(unittest.TestCase):
    def test_disjoint(self):
        groups = e.curriculum()
        self.assertEqual(len(e.phrases(groups)), 230)
        for suite in (e.base.CAL, e.base.NOVEL, e.TRANSFER, e.CONFIRM):
            e.base.language(suite)
            self.assertTrue(e.phrases(groups).isdisjoint(e.phrases(suite)))

    def test_split_guards(self):
        x = np.zeros((e.j.NOBS, e.j.WIDTH), np.float32)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            e.validate(dict(train=[(x, {})], test=[(x, {})]))
        x[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "invalid"):
            e.validate(dict(train=[(x, {})]))

    def test_only_text_and_action_change(self):
        rows = e.generated(3800000, 1)
        net = e.j.Joint("small")
        weights = {k: v.clone() for k, v in net.named_parameters()}
        e.adapt(net, rows, e.curriculum(), 36, 1, "cpu")
        changed = {k for k, v in net.named_parameters() if not torch.equal(v, weights[k])}
        self.assertEqual(changed, {"text.weight", "action.weight", "action.bias"})

    def test_wrong_initial_state_counts_even_if_final_matches(self):
        logits = torch.tensor([[12.0, 0, 0, 0, 0]])
        data = logits, [0], [dict(channels=2, through=0)], [dict(channels=2, through=1)]
        self.assertEqual(e.estimated_state(data, 1.0, 0.0), dict(correct=0, wrong=1, asks=0))

    def test_reversible_and_failed_sequences(self):
        recipe = dict(e.organic28.design(3900000), through=0)
        rows = [(None, recipe)] * 3

        def change(n):
            return dict(status="proposal", predicted_through=n)

        with patch.object(
            e.j,
            "predict",
            side_effect=[change(1), change(0), change(0), change(1), dict(status="ask")],
        ):
            self.assertEqual(e.roundtrips(None, rows), dict(restored=1, wrong=1, asked=1))

    def test_agreement_requires_action_and_target(self):
        p = dict(status="proposal", action="open_next", predicted_through=1, confidence=0.9)
        result = e.agree([p, dict(p, confidence=0.85)])
        self.assertTrue(result["review_required"])
        self.assertEqual(result["confidence"], 0.85)
        for other in (dict(status="ask"), dict(p, action="open_all"), dict(p, predicted_through=2)):
            self.assertEqual(e.agree([p, other])["status"], "ask")
        with self.assertRaisesRegex(ValueError, "two"):
            e.agree([p])
