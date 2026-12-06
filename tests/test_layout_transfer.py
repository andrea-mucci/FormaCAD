import unittest

from formacad.data import compound_examples
from formacad.eval import layout_transfer


class LayoutTransfer(unittest.TestCase):
    def test_paired_designs_rotate_offsets_and_preserve_profiles(self):
        pairs = layout_transfer.panel()
        self.assertEqual(len(pairs), 96)
        for horizontal, vertical in pairs:
            self.assertEqual(
                sorted(compound_examples.signature(horizontal)),
                sorted(compound_examples.signature(vertical)),
            )
            for name, group in horizontal["groups"].items():
                x, y = group["offsets"][0]
                self.assertEqual(vertical["groups"][name]["offsets"], [[-y, x]])
                self.assertLess(abs(y), 0.25)

    def test_unordered_preserves_multiplicity_missing_and_confidence(self):
        cases = [((2, 1, 2), [dict(network=((2, 2, 1), 0.6), solver=None)])]
        truth, rows = layout_transfer.unordered(cases)[0]
        self.assertEqual(truth, (1, 2, 2))
        self.assertEqual(rows, [dict(network=(truth, 0.6), solver=None)])
        self.assertEqual(cases[0][0], (2, 1, 2))

    def test_matching_uses_only_centers_and_requires_one_nearby_prediction_per_cut(self):
        import numpy as np
        from formacad.kernel import compound_stock

        source = layout_transfer.pair(0)[0]
        xy = np.array([cut[:2] for cut in compound_stock.cuts(source)])
        rows = [dict(network=((1, 3), 0.6))]
        match = layout_transfer.spatial
        self.assertEqual(match(source, xy[::-1], rows)[0]["network"], ((3, 1), 0.6))
        for wrong in (xy[:1], xy + 3, xy[[0, 0]]):
            self.assertIsNone(match(source, wrong, rows)[0]["network"])

    def test_private_review_keeps_positions_and_never_approves(self):
        from formacad.cli import review_cuts
        from formacad.models import cut_recognition

        _, obs = compound_examples.generate("train", 0)
        result = review_cuts.inspect(obs, [cut_recognition.CutEncoder().eval()])
        self.assertEqual(result["decision"], "ask")
        self.assertFalse(result["approved"])
        self.assertEqual(len(result["regions"]), 2)
        self.assertTrue(all(len(r["observed_center_xy_mm"]) == 2 for r in result["regions"]))
