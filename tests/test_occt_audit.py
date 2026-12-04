import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/occt-audit.py"
audit = runpy.run_path(str(SCRIPT))["audit"]
DEMO = ROOT / "results/language/demo"


class OcctAuditTests(unittest.TestCase):
    def test_standalone_and_manifest(self):
        report = audit([DEMO / "part.step", DEMO])
        self.assertTrue(report["ok"])
        self.assertEqual(report["verified_files"], 3)
        first = report["inputs"][0]["records"][0]
        self.assertFalse(first["compared_to_manifest"])
        self.assertEqual(first["topology"]["solid"], 1)
        self.assertGreater(first["topology"]["face"], 0)
        self.assertEqual(len(first["bounds_mm"]), 6)
        self.assertTrue(all(r["relative_error"] <= 1e-6 for r in report["inputs"][1]["records"]))

    def test_mismatches_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "demo"
            shutil.copytree(DEMO, path)
            manifest = path / "result.json"
            original = manifest.read_text()
            for key, value in [("sha256", "changed"), ("volume_mm3", 1), ("step", "missing.step")]:
                data = json.loads(original)
                data["checks"][0][key] = value
                manifest.write_text(json.dumps(data))
                self.assertFalse(audit([path])["ok"])
            manifest.write_text(original)
            (path / "part.py").write_text("changed")
            self.assertFalse(audit([path])["ok"])

    def test_reject_non_solid_and_continue_after_bad_input(self):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
        from OCP.gp import gp_Pnt
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "edge.stp"
            edge = BRepBuilderAPI_MakeEdge(gp_Pnt(0, 0, 0), gp_Pnt(1, 0, 0)).Edge()
            writer = STEPControl_Writer()
            self.assertEqual(writer.Transfer(edge, STEPControl_AsIs), IFSelect_RetDone)
            self.assertEqual(writer.Write(str(path)), IFSelect_RetDone)
            bad = path.with_name("invalid.step")
            bad.write_text("not a STEP file")
            dest = path.with_name("report.json")
            proc = subprocess.run(
                [sys.executable, SCRIPT, path, bad, DEMO / "part.step", "--output", dest],
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 1)
            report = json.loads(dest.read_text())
            self.assertFalse(report["ok"])
            self.assertEqual([r["ok"] for r in report["inputs"]], [False, False, True])
            self.assertEqual(report["verified_files"], 1)
