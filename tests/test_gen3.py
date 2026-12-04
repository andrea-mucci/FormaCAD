"""Exercise the integrated proposal, fallback disclosure and persistent CAD graph."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from cadbench import bench3, cad_request, example3, gen2, gen3, import_cq, import_fc
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle


class Integration(unittest.TestCase):
    def test_example(self):
        prompt, target = example3.example()
        for mode in ("gen3-strict", "gen3"):
            a = cad_request.propose(prompt, mode)
            self.assertEqual(a["pipeline"], "segmented")
            self.assertEqual(len(a["segments"]), 5)
            self.assertEqual([x["method"] for x in a["generated"]], ["formula3"] * 4)
            self.assertEqual(gen2.replay(a), target | dict(edits=[]))
            with tempfile.TemporaryDirectory() as tmp:
                page = cad_request.review(a, Path(tmp) / "review").read_text()
                self.assertIn("Predicted operation boundaries", page)
                self.assertIn("formula3", page)

    def test_native(self):
        d = bench3.OUT / "demo"
        request = json.loads((d / "request.json").read_text())
        saved = json.loads((bench3.OUT / "example/proposal.json").read_text())
        self.assertEqual(gen2.replay(saved), request | dict(edits=[]))
        with tempfile.TemporaryDirectory() as tmp:
            for graph in [
                import_cq.extract(d / "part.py"),
                import_fc.extract(d / "part.FCStd", Path(tmp) / "ref.brep"),
            ]:
                self.assertEqual(graph["metadata"]["relations"], request["relations"])
                for edit in [{}, *request["edits"]]:
                    self.assertTrue(
                        compare_shapes(build(graph, edit or None)[0], oracle(request, edit))["ok"]
                    )

    def test_units(self):
        text = gen3.normalize(
            "All dimensions in mm. Plate width 120, depth 8 cm, thickness 6. Hole at (10, -12) mm diameter 4."
        )
        self.assertIn("width 120 mm, depth 8 cm, thickness 6 mm", text)
        self.assertIn("X 10 mm, Y -12 mm diameter 4 mm", text)
        self.assertEqual(gen3.normalize("width 10"), "width 10")

    def test_disagreement(self):
        new, old = Mock(), Mock()
        new.inspect.return_value = dict(request={"width": 3}, bindings=[], segments=["a", "b"])
        old.inspect.return_value = dict(request={"width": 4}, bindings=[], questions=[])
        a = gen3.Parser(new, old).inspect("Plate and a hole")
        self.assertEqual(a["pipeline"], "gen2")
        self.assertTrue(a["questions"])
        self.assertEqual(a["comparison"]["segmented_alternative"]["request"], {"width": 3})
        self.assertFalse(a["comparison"]["agreement"])

    def test_strict_rejects_instead_of_falling_back(self):
        new = Mock()
        new.inspect.side_effect = ValueError("Uncertain")
        with self.assertRaisesRegex(ValueError, "Uncertain"):
            gen3.Parser(new, None).inspect("Plate and a hole")
        with self.assertRaisesRegex(ValueError, "unsupported"):
            gen3.Parser(new, Mock()).inspect("Plate with fillets and a hole")

    def test_checkpoint_hashes(self):
        for key in ("links", "formula", "segment"):
            report = json.loads((bench3.OUT / (key + ".json")).read_text())
            self.assertEqual(bench3.weights()[key + "3.pt"], report["sha256"])
