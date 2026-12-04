import json
import unittest
import torch
from cadbench import frame as f, general as g, cad_request


class FrameTests(unittest.TestCase):
    def test_padding_and_gradients(self):
        torch.manual_seed(8)
        net = f.Transformer(8).eval()
        x = torch.tensor([[2, 3, 4, 5]])
        r, h = net(x)
        rp, hp = net(torch.tensor([[2, 3, 4, 5, 0, 0]]))
        torch.testing.assert_close(r, rp[:, :4], atol=1e-5, rtol=1e-5)
        for a, b in zip(h, hp, strict=True):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        (r.square().mean() + sum(t.square().mean() for t in h)).backward()
        self.assertTrue(
            all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        )
        self.assertGreater(net.attention.self_attn.in_proj_weight.grad.abs().sum(), 0)

    def test_references(self):
        self.assertEqual(f.reference(["previous"], 4), (3, "previous"))
        self.assertEqual(f.reference(["first", "feature"], 4), (1, "first"))
        for words in ([], ["third"], ["first", "second"]):
            with self.assertRaises(ValueError):
                f.reference(words, 3)

    def test_rotation_order(self):
        def clause(text):
            return g.fragments("Hole X 1 mm Y 2 mm diameter 4 mm " + text)[0]

        self.assertFalse(f.check_rotation(*clause("about X 20 degrees then about Y -10 degrees")))
        with self.assertRaisesRegex(ValueError, "Reversing"):
            f.check_rotation(*clause("about Y 20 degrees then about X 10 degrees"))
        self.assertTrue(f.check_rotation(*clause("20 degrees and 10 degrees")))

    def test_copy_intent(self):
        for text, expected in [
            ("reflect top to bottom", "y"),
            ("mirror across y", "x"),
            ("reflect both axes", "both"),
            ("one only", "none"),
            ("distance from vertical centerline", None),
        ]:
            self.assertEqual(f.reflection(text.split()), expected)

    @unittest.skipUnless((f.OUT / "example/proposal.json").exists(), "packaged example required")
    def test_packaged_example(self):
        prompt = json.loads((f.OUT / "example/proposal.json").read_text())["prompt"]
        expected = json.loads((f.OUT / "demo/request.json").read_text()) | dict(edits=[])
        a = cad_request.propose(prompt, "frame")
        self.assertEqual(a["request"], expected)
        self.assertEqual(a["encoder"], "transformer")
        self.assertTrue(a["review_required"])
