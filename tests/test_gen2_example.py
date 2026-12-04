"""Reproduce the published program and verify both editable exports."""

import json
from pathlib import Path
import tempfile
import unittest
from cadbench import cad_request, gen2, import_cq, import_fc
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle

ROOT = Path(__file__).resolve().parents[1] / "results/gen2"


class Example(unittest.TestCase):
    def test_replay(self):
        a = json.loads((ROOT / "example/proposal.json").read_text())
        self.assertEqual(gen2.replay(a), a["request"])
        for mode in ("gen2-strict", "gen2"):
            self.assertEqual(cad_request.propose(a["prompt"], mode)["request"], a["request"])
        a["program"][1][0] = "kind=unknown"
        with self.assertRaises(ValueError):
            gen2.replay(a)

    def test_native(self):
        d = ROOT / "demo"
        request = json.loads((d / "request.json").read_text())
        self.assertEqual(
            request | dict(edits=[]),
            json.loads((ROOT / "example/proposal.json").read_text())["request"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            for g in [
                import_cq.extract(d / "part.py"),
                import_fc.extract(d / "part.FCStd", Path(tmp) / "ref.brep"),
            ]:
                self.assertEqual(g["metadata"]["relations"], request["relations"])
                for edit in [{}, *request["edits"]]:
                    self.assertTrue(
                        compare_shapes(build(g, edit or None)[0], oracle(request, edit))["ok"]
                    )
