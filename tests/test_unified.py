import json
from pathlib import Path
import tempfile
import unittest
import torch
from cadbench import unified as u, cad_request
from cadbench.unified_eval import mapped
from cadbench.unified_data import data


class UnifiedTests(unittest.TestCase):
    def test_labels_and_gradients(self):
        row = next(data())
        words, roles, tags = u.labels(row)[1]
        net = u.Net(3)
        r, heads = net(torch.ones((1, len(words)), dtype=torch.long))
        ce = torch.nn.functional.cross_entropy
        loss = ce(r[0], torch.tensor(roles)) + sum(
            ce(h, torch.tensor([v])) for h, v in zip(heads, tags, strict=True)
        )
        loss.backward()
        self.assertTrue(
            all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        )

    def test_units_and_invalid_input(self):
        c = u.parse("Plate 5 in 6 cm 4 mm; hole -2 mm 0 mm 3 mm")
        self.assertEqual([m[1] for m in c[0][1]], [127, 60, 4])
        for bad in [
            "hole 1 2 3",
            "hole 1 mm 2 mm 3 mm 60 degrees",
            "hole - 1 mm 2 mm 3 mm",
            "hole 1/2 in 2 mm 3 mm",
        ]:
            with self.assertRaises(ValueError):
                u.parse("Plate 5 in 6 cm 4 mm; " + bad)

    def test_repair_and_plate_last(self):
        c = u.parse("Hole 40 mm 0 mm 6 mm. Plate 100 mm 50 mm 10 mm")
        tags = dict(kind="hole", x_from="center", y_from="center", mirror="none")
        opts = [
            [(-0.1, (tags, ("y", "x", "diameter"))), (-0.2, (tags, ("x", "y", "diameter")))],
            [(-0.1, (dict(kind="plate"), u.STOCK))],
        ]
        with self.assertRaises(ValueError):
            u.decode(c, opts, 1)
        a = u.decode(c, opts)
        self.assertEqual(a["rank"], 2)
        self.assertTrue(a["repairs"])
        self.assertEqual(a["original"]["request"]["parameters"]["f1_y"], 40)
        self.assertEqual(a["request"]["parameters"]["f1_x"], 40)
        row = dict(
            bindings=["old_x", "old_y", "d", "w", "h", "t"], request=dict(edits=[dict(old_x=33)])
        )
        self.assertEqual(mapped(row, a), [dict(f1_x=33)])

    def test_dangling_link(self):
        c = u.parse("Plate 100 mm 50 mm 10 mm. Hole 0 mm 0 mm same diameter")
        with self.assertRaisesRegex(ValueError, "preceding"):
            u.assemble(
                c, [(dict(kind="plate"), u.STOCK), (dict(kind="hole"), ("x", "y", "diameter"))]
            )

    @unittest.skipUnless(u.WEIGHTS.exists(), "packaged checkpoint required")
    def test_proposal(self):
        folder = u.ROOT / "results/unified"
        prompt = json.loads((folder / "example/proposal.json").read_text())["prompt"]
        a = cad_request.propose(prompt, "unified")
        target = json.loads((folder / "demo/request.json").read_text())
        self.assertEqual(a["request"], target | dict(edits=[]))
        self.assertTrue(a["review_required"])
        with tempfile.TemporaryDirectory() as d:
            html = cad_request.review(a, Path(d) / "review").read_text()
            self.assertNotIn("/*PROPOSAL*/", html)
            self.assertIn("f1_diameter", html)
