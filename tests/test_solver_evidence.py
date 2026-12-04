import copy
import json
import math
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

from cadbench import import_cq, import_fc
from cadbench.design import build, resolve
from cadbench.phase1 import ROOT
from cadbench.solver_evidence import audit
from tests.test_solver_writer import cylinder


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.patch = {"Width": 9}
        common = dict(
            fully_constrained=True,
            dof=0,
            relations=[["DistanceX", 0, 1, -1, 1, -2000, 0]],
            constraint_count=1,
        )
        self.cases = [
            dict(common, set={}, sha256="a", datums=[8], solid_changed=False),
            dict(common, set=self.patch, sha256="b", datums=[9], solid_changed=True),
        ]
        self.probes = [dict(copy.deepcopy(c), edit=c["set"]) for c in self.cases]

    def check(self):
        return audit(
            dict(cases=self.cases, source_sha256="s"),
            dict(probes=self.probes),
            "s",
            [dict(sha256="a"), dict(sha256="b")],
            [self.patch],
        )

    def test_evidence_requires_matching_relationships_and_values(self):
        self.assertEqual(self.check()["dimensions"], 2)
        for key, value in [
            ("relations", [["DistanceX", 1, 1, -1, 1, -2000, 0]]),
            ("datums", [8]),
            ("dof", 1),
            ("edit", {}),
        ]:
            with self.subTest(key=key):
                old = self.probes[1][key]
                self.probes[1][key] = value
                with self.assertRaises(ValueError):
                    self.check()
                self.probes[1][key] = old
        self.cases[1]["sha256"] = "wrong"
        with self.assertRaises(ValueError):
            self.check()

    def test_changed_external_projection_is_not_accepted(self):
        self.cases[1]["frames"] = [{"external": [["Sketch", "Edge4"]]}]
        self.probes[1]["frames"] = [{"external": [["Sketch", "Edge3"]]}]
        with self.assertRaisesRegex(ValueError, "external link"):
            self.check()

    def test_unchanged_volume_requires_a_real_datum_change(self):
        self.cases[1]["solid_changed"] = False
        self.assertEqual(self.check()["states"], 2)
        self.cases[1]["datums"] = self.probes[1]["datums"] = [8]
        with self.assertRaisesRegex(ValueError, "changed sketch dimension"):
            self.check()

    def test_solver_exports_keep_live_drivers(self):
        fixture = cylinder()
        graph = dict(
            nodes=[dict(fixture["node"], id="Turn")], final="Turn", parameters=fixture["params"]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / "job.json"
            job.write_text(json.dumps(graph))
            subprocess.run(
                [
                    ROOT / "scripts/freecad-python",
                    ROOT / "cadbench/rebuild_fc.py",
                    job,
                    root / "native",
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            program = root / "part.py"
            program.write_text(resolve(graph)[1])
            self.assertAlmostEqual(
                runpy.run_path(str(program))["result"].val().Volume(), 160 * math.pi
            )
            for recovered in (
                import_cq.extract(program),
                import_fc.extract(root / "native/part.FCStd", root / "saved.brep"),
            ):
                self.assertEqual(recovered["metadata"]["history_scope"], "original_constraints")
                solid, _ = build(recovered, {"Diameter": 12, "Sketch_C10": 7})
                self.assertAlmostEqual(solid.Volume(), 252 * math.pi)
                recovered["nodes"][0]["solver"]["bindings"]["9"] = "1 mm"
                with self.assertRaisesRegex(ValueError, "altered sketch bindings"):
                    resolve(recovered)
