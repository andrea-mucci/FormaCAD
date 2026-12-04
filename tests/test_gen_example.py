"""Verify the released language example and its persisted CAD dependencies."""

import json
from pathlib import Path
import tempfile
import unittest

from cadbench import cad_request, import_cq, import_fc
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle, expand_parameters
from cadbench.gen_affine import cases


class Example(unittest.TestCase):
    def test_matching_nominal_distinct_edit(self):
        rows = {r["id"]: r["target"] for r in cases()}
        for a, b in [("half-0", "minus_six-0"), ("double-0", "plus_three-0")]:
            x, y = rows[a], rows[b]
            self.assertEqual(expand_parameters(x), expand_parameters(y))
            patch = x["edits"][0]
            self.assertEqual(patch, y["edits"][0])
            self.assertNotEqual(
                expand_parameters(x, patch)["f4_diameter"],
                expand_parameters(y, patch)["f4_diameter"],
            )

    def test_release_round_trip(self):
        out = Path(__file__).resolve().parents[1] / "results/gen"
        sample = json.loads((out / "example/proposal.json").read_text())
        request = json.loads((out / "demo/request.json").read_text())
        a = cad_request.propose(sample["prompt"], "gen")
        self.assertEqual(a["request"], request | dict(edits=[]))
        self.assertTrue(a["generated"])
        self.assertTrue(request["relations"])
        with tempfile.TemporaryDirectory() as tmp:
            d = out / "demo"
            for g in [
                import_cq.extract(d / "part.py"),
                import_fc.extract(d / "part.FCStd", Path(tmp) / "ref.brep"),
            ]:
                self.assertEqual(g["metadata"]["relations"], request["relations"])
                for edit in request["edits"]:
                    self.assertTrue(compare_shapes(build(g, edit)[0], oracle(request, edit))["ok"])
