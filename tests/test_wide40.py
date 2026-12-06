import unittest
import torch
from cadbench import shared40 as m


class WideningTests(unittest.TestCase):
    def test_nonbinary_expansion(self):
        torch.manual_seed(40)
        parent = m.base.Shared(m.base.s.f.Fusion(), m.q.j.Joint("scaled"), True).eval()
        net = m.Shared("wide3").inherit(parent).eval()
        obs = torch.randn(2, 11, 130)
        words = torch.tensor([m.q.m.tokens("open every channel")] * 2)
        with torch.no_grad():
            for got, want in zip(net.editor(obs, words), parent.editor(obs, words), strict=True):
                torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
        self.assertEqual(net.editor.blocks.layers[0].self_attn.num_heads, 12)
        with self.assertRaises(ValueError):
            m.Editor("wide0")

    def test_compare_pairs_seeds_and_rejects_changed_parent(self):
        from cadbench.compare40 import compare

        def report(i, arms):
            row = dict(channel_state_accuracy=1, iou48=0.8, radius_mae_mm=1, height_mae_mm=2)
            return dict(
                private=True,
                seed=i,
                steps=5,
                sources={},
                identities=dict(fresh=[2]),
                weights=dict(parent=str(i), wide3="w"),
                details=dict(fresh={k: [row] for k in arms}),
            )

        base = [report(i, ("parent", "compact", "large")) for i in (1, 2)]
        wide = [report(i, ("wide3",)) for i in (2, 1)]
        r = compare(base, wide, "wide3")
        self.assertEqual(r["results"]["fresh"]["iou48"]["wider_minus"]["compact"]["bounds"], [0, 0])
        wide[0]["weights"]["parent"] = "other"
        with self.assertRaises(ValueError):
            compare(base, wide, "wide3")
