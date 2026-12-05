import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cadquery as cq

from cadbench import grabcad17 as g, organic16 as org, organic16_demo as demo


class Intake(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "batch"
        (self.root / "evidence.txt").write_bytes(b"synthetic test only")

    def row(self, key):
        r = demo.fixture(self.root, key, demo.pod(4), fmt="binary")
        r.update(
            source="https://grabcad.com/library/example-part-1",
            evidence=dict(path="evidence.txt", sha256=org.digest(b"synthetic test only")),
        )
        return r

    def run_batch(self, *rows):
        return g.build(demo.manifest(self.root, rows), self.output)

    def test_pending_template(self):
        with patch.object(org, "asset", side_effect=AssertionError):
            self.assertEqual(self.run_batch(g.template())["accepted"], 0)
        self.assertEqual((self.output / "dataset/index.jsonl").read_text(), "")

    def test_step_and_stl(self):
        a, b = self.row("block"), self.row("pod")
        p = self.root / "block.step"
        cq.exporters.export(cq.Workplane("XY").box(3, 5, 7), str(p))
        a.update(path=p.name, sha256=org.digest(p.read_bytes()))
        report = self.run_batch(a, b)
        self.assertEqual(report["accepted"], 2)
        self.assertFalse(report["publication_approved"])
        records = org.inventory(self.output / "inventory.jsonl")
        self.assertEqual(records["pod"]["sha256"], b["sha256"])
        self.assertEqual(records["block"]["grabcad17"]["source_sha256"], a["sha256"])
        self.assertEqual(records["block"]["rights"]["weight_release"], "unknown")
        index = [
            json.loads(line)
            for line in (self.output / "dataset/index.jsonl").read_text().splitlines()
        ]
        self.assertAlmostEqual(index[0]["mesh"]["volume_mm3"], 105)
        self.assertTrue(all((self.output / "dataset" / x["file"]).exists() for x in index))

    def test_dispute_and_evidence(self):
        a, b, c = self.row("a"), self.row("b"), self.row("c")
        b["rights"]["local_training"] = "deny"
        c["evidence"]["sha256"] = "0" * 64
        self.assertEqual(self.run_batch(a, b, c)["accepted"], 0)

    def test_bad_url_and_external_reference(self):
        a = self.row("a")
        a["source"] = "https://grabcad.com.example/library/model"
        self.assertEqual(self.run_batch(a)["accepted"], 0)
        with patch.object(g.subprocess, "run", side_effect=AssertionError):
            with self.assertRaises(ValueError):
                g.triangulate(b"ISO-10303-21;REFERENCE;")

    def test_inert_native(self):
        r = self.row("native")
        p = self.root / "part.FCStd"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr(
                "Document.xml",
                '<Document><Objects><Object type="PartDesign::Body"/></Objects></Document>',
            )
            z.writestr("macro.py", "raise AssertionError")
        r.update(path=p.name, sha256=org.digest(p.read_bytes()))
        with patch.object(g.subprocess, "run", side_effect=AssertionError):
            report = self.run_batch(r)
        self.assertEqual(report["native_inventoried"], 1)
        self.assertEqual(report["accepted"], 0)
        self.assertIn("PartDesign::Body", (self.output / "native.json").read_text())
        self.assertFalse((self.output / "mesh").exists())

    def test_invalid_geometry(self):
        r = self.row("broken")
        p = self.root / r["path"]
        p.write_bytes(b"invalid STL")
        r["sha256"] = org.digest(p.read_bytes())
        self.assertEqual(self.run_batch(r)["accepted"], 0)
        self.assertEqual((self.output / "inventory.jsonl").read_text(), "")
        self.assertFalse(list((self.output / "mesh").iterdir()))

    def test_timeout(self):
        with patch.object(
            g.subprocess, "run", side_effect=g.subprocess.TimeoutExpired("worker", 60)
        ):
            with self.assertRaisesRegex(ValueError, "timeout"):
                g.triangulate(b"ISO-10303-21;")

    def test_source_holdout(self):
        a, b = self.row("a"), self.row("b")
        b["split"] = "test"
        b["creator_id"] = "second"
        other = demo.encode(demo.pod(5), "binary")
        (self.root / b["path"]).write_bytes(other)
        b["sha256"] = org.digest(other)
        self.assertEqual(self.run_batch(a, b)["accepted"], 0)
