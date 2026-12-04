import math
from pathlib import Path
import runpy
import tempfile
import unittest
from xml.etree import ElementTree as ET

from cadbench import classic_part, corpus, synthetic_parts as synth
from cadbench.design import build, compare_shapes
from cadbench.fixtures import write_rows, write_json
from cadbench.import_cq import extract
from cadbench.phase1 import ROOT, run
from cadbench.roundtrip import verify


class CommunityTests(unittest.TestCase):
    def test_independent_inventory_and_selection(self):
        holdout = corpus.read_rows(ROOT / "results/phase1-community/holdout.jsonl")
        previous = corpus.read_rows(
            ROOT / "results/phase1-corpus/inventory.jsonl"
        ) + corpus.read_rows(ROOT / "results/sources/inventory.jsonl")
        self.assertEqual(len(holdout), 50)
        self.assertEqual(len({r["sha256"] for r in holdout} - {r["sha256"] for r in previous}), 50)
        self.assertTrue(
            all(r["revision"] == corpus.HOLDOUT_REV and not r["training_approved"] for r in holdout)
        )
        tree = dict(
            sha=corpus.HOLDOUT_REV,
            tree=[
                dict(type="blob", mode="100644", path=r["path"], size=r["bytes"], sha=r["git_blob"])
                for r in reversed(holdout)
            ],
        )
        self.assertEqual(
            [r["path"] for r in corpus.select_holdout(tree)], [r["path"] for r in holdout]
        )
        with self.assertRaises(ValueError):
            corpus.select_holdout(dict(tree, truncated=True))

    def test_synthetic_templates_and_edits(self):
        self.assertEqual(list(synth.samples(2, 3)), list(synth.samples(2, 3)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.py"
            for kind, p, patches in synth.samples(1, 42):
                for change in [{}, *patches]:
                    path.write_text(synth.program(kind, p | change))
                    actual, _ = build(extract(path))
                    expected, volume = synth.oracle(kind, p | change)
                    self.assertTrue(math.isclose(actual.Volume(), volume, rel_tol=1e-8))
                    self.assertTrue(compare_shapes(expected, actual)["ok"])

    def test_shallow_taper_preserves_volume_and_reimports(self):
        import cadquery as cq

        # A flared pedestal with a small draft that a single revolution may flatten.
        points = [[0, 0], [5, 0], [4.999, 20], [8, 20], [8, 24], [0, 24], [0, 0]]
        for loop in (points, list(reversed(points))):
            nodes = classic_part.radial_stock([["loop", *loop]])
            self.assertEqual(sum(n["op"] == "frustum" for n in nodes), 1)
        graph = dict(
            nodes=nodes,
            parameters=dict(StockScale=1.0),
            final="Stock",
            metadata={"history_scope": "profile_snapshot"},
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            solid, code = build(graph)
            volume = math.pi * (20 * (25 + 5 * 4.999 + 4.999**2) / 3 + 4 * 64)
            self.assertTrue(math.isclose(solid.Volume(), volume, rel_tol=1e-8))
            (root / "part.py").write_text(code)
            for name, factor in [("nominal", 1), ("changed", 1.1)]:
                ref = cq.Solid.makeCone(5 * factor, 4.999 * factor, 20).fuse(
                    cq.Solid.makeCylinder(8 * factor, 4, (0, 0, 20))
                )
                ref.exportBrep(str(root / (name + ".brep")))
            specs = [
                dict(
                    source="part.py",
                    reference="nominal.brep",
                    edits=[dict(set={"StockScale": 1.1}, reference="changed.brep")],
                )
            ]
            write_rows(root / "manifest.jsonl", specs)
            self.assertEqual(run(specs, root, root / "converted", timeout=300)["grades"], {"B": 1})
            self.assertEqual(verify(root)["comparisons_passed"], 4)

    def test_old_extrusion_direction_and_taper_guard(self):
        from tests.test_legacy import prop, ring

        sk = ring(4, 0, "")
        placement = prop(
            "Placement", '<PropertyPlacement Px="0" Py="0" Pz="0" Q0="0" Q1="0" Q2="0" Q3="1"/>'
        )
        ext = (
            placement
            + prop("Base", '<Link value="Sketch"/>')
            + prop("Dir", '<PropertyVector valueX="0" valueY="0" valueZ="-6"/>')
            + prop("Solid", '<Bool value="true"/>')
            + prop("Shape", '<Part file="shape.brp"/>')
            + prop("TaperAngle", '<Float value="0"/>')
        )
        xml = f'<Document><Objects><Object name="Sketch" type="Sketcher::SketchObject"/><Object name="Extrude" type="Part::Extrusion"/></Objects><ObjectData><Object name="Sketch"><Properties>{sk}</Properties></Object><Object name="Extrude"><Properties>{ext}</Properties></Object></ObjectData></Document>'
        graph = classic_part.translate(ET.fromstring(xml))
        shape, _ = build(graph, {"Length": 7})
        self.assertAlmostEqual(shape.BoundingBox().zmin, -7)
        with self.assertRaises(ValueError):
            classic_part.translate(ET.fromstring(xml.replace('Float value="0"', 'Float value="3"')))

    def test_join_does_not_double_count_snapshots(self):
        report = runpy.run_path(str(ROOT / "scripts/community-report.py"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = dict(
                path="part.FCStd",
                source="freecad",
                sha256="one",
                repository="example",
                family="parts",
                training_approved=False,
            )
            inv = root / "inventory"
            write_rows(inv, [entry])
            base = dict(
                inventory_sha256=corpus.digest(inv.read_bytes()),
                repeated_document_xml=[],
                coincident_nominal_groups=[],
            )
            exports = [dict(format=k, ok=True, passed=1) for k in ["cadquery", "freecad"]]
            row = dict(
                entry,
                grade="B",
                translated=True,
                both_exports_verified=True,
                tested_patches=[],
                exports=exports,
            )
            write_json(root / "history", dict(base, records=[row]))
            snap = dict(entry, status="verified", solids=2, checks=4)
            write_json(root / "snap", dict(base, records=[snap]))
            args = ("sample", inv, root / "history", root / "history", root / "snap")
            totals = report["counts"](report["join"](*args))
            self.assertEqual(
                (totals["matched"], totals["additional_snapshots"], totals["either"]), (1, 0, 1)
            )
            write_json(root / "snap", dict(base, records=[dict(snap, checks=3)]))
            with self.assertRaises(ValueError):
                report["join"](*args)

    def test_edit_evidence_stays_separate_from_nominal_grade(self):
        report = runpy.run_path(str(ROOT / "scripts/community-report.py"))
        row = dict(path="example", sha256="one", result="B")
        record = dict(
            path="example",
            sha256="one",
            trials=[dict(passed=True), dict(passed=False, reason="invalid finish")],
        )
        evidence = dict(records=[record], attempts=2, passed=1)
        report["attach_edits"]([row], evidence)
        self.assertEqual(
            (row["result"], row["probe_result"], row["probe_errors"]),
            ("B", "1/2", ["invalid finish"]),
        )
        for invalid in [[], [record, record], [dict(record, sha256="other")]]:
            with self.assertRaises(ValueError):
                report["attach_edits"]([row], dict(evidence, records=invalid))

    def test_synthetic_package_rejects_changed_targets(self):
        bundle = runpy.run_path(str(ROOT / "scripts/package-synthetic.py"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "summary.json", dict(sha256="wrong"))
            (root / "pairs.jsonl").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                bundle["package"](root, root / "out")
