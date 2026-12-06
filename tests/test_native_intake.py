import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

from formacad.inspect import native_intake as intake
from formacad.eval import real
from tests.test_native18 import DOC
from tests.test_training_pool import row


class NativeReview(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source.FCStd"
        with zipfile.ZipFile(self.source, "w") as archive:
            archive.writestr("Document.xml", DOC)
            archive.writestr("macro.py", "raise RuntimeError")
        (self.root / "rights.txt").write_text("Synthetic fixture only")
        (self.root / "metrology.txt").write_text("Synthetic checks only")
        self.capture = self.root / "capture.json"
        self.points = [
            [3 * math.cos(i * math.pi / 8), 3 * math.sin(i * math.pi / 8), z]
            for i in range(16)
            for z in (0, 5)
        ]
        self.capture.write_text(json.dumps(self.points))
        self.packet = dict(
            schema="formacad.private.native-review.v1",
            identity={k: "new_" + k for k in intake.IDENTITY},
            feature="Pad",
            review=dict.fromkeys(intake.REVIEW, True),
            reviewer="fixture",
            license="fixture",
            intended_use="local_training_candidate",
            frame="local_sketch_mm",
            measured_mm=[6, 6, 5],
            uncertainty_mm=[0.05] * 3,
            tolerance_mm=0.25,
        )
        self.save()
        rows = [row(0)] + [row(i, "evaluation_only") for i in range(1, 201)]
        self.index = self.root / "index.jsonl"
        self.index.write_text("\n".join(map(json.dumps, rows)))
        self.listing = self.root / "list"
        self.listing.write_text(str(self.root))
        release = self.root / "release"
        real.write(release, dict(rows=[dict(key="private_0")]))
        self.standing = self.root / "standing"
        real.freeze(self.listing, [release], self.standing)

    def save(self):
        self.packet["sha256"] = {name: real.file_hash(self.root / name) for name in intake.FILES}
        (self.root / "native-review.json").write_text(json.dumps(self.packet))

    def check(self, suffix="output"):
        return intake.review(self.root, self.listing, self.standing, self.root / suffix)

    def test_static_census_keeps_failures_and_deduplicates(self):
        (self.root / "copy.fcstd").write_bytes(self.source.read_bytes())
        (self.root / "broken.FCStd").write_bytes(b"broken")
        (self.root / "alias.FCStd").symlink_to(self.source)
        report = intake.census([self.root])
        self.assertEqual(report["files"], 3)
        for field in (
            "parsed",
            "duplicates",
            "static_failures",
            "with_pad",
            "with_sketch",
            "with_constraints",
        ):
            self.assertEqual(report[field], 1)
        self.assertEqual(report["promoted"], 0)

    def test_checked_edit_remains_private_and_pending(self):
        result = self.check()
        self.assertEqual(result["status"], "manual_review_only")
        self.assertFalse(result["scale_verified"])
        self.assertEqual(result["promoted"], 0)
        self.assertNotIn("new_creator", json.dumps(result))
        output = self.root / "output" / "pending"
        self.assertEqual(real.read(output / "review.json")["packet"], self.packet)
        self.assertAlmostEqual(real.read(output / "edited" / "recipe.json")["length_mm"], 5.5)
        with self.assertRaises(FileExistsError):
            self.check()

    def test_reject_stale_hash_or_missing_permission(self):
        self.capture.write_text("[]")
        with self.assertRaises(ValueError):
            self.check()
        self.packet["review"]["local_training_allowed"] = 1
        self.save()
        with self.assertRaises(ValueError):
            intake.evidence(self.root)

    def test_reject_identity_overlap_and_inventory_drift(self):
        for key in intake.IDENTITY:
            self.packet["identity"][key] = " PRIVATE_2 "
            self.save()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check()
            self.packet["identity"][key] = "new_" + key
        self.save()
        self.index.write_text(self.index.read_text() + "\n")
        with self.assertRaises(ValueError):
            self.check()

    def test_reject_uncertain_measurement_or_shifted_capture(self):
        self.packet["measured_mm"][0] = 6.22
        self.save()
        with self.assertRaises(ValueError):
            self.check()
        self.assertFalse((self.root / "output" / "pending").exists())
        self.packet["measured_mm"][0] = 6
        self.capture.write_text(json.dumps([[x + 1, y, z] for x, y, z in self.points]))
        self.save()
        with self.assertRaises(ValueError):
            self.check("shift")

    def test_reject_symlink_duplicate_and_redact_cli(self):
        rights = self.root / "rights.txt"
        rights.unlink()
        rights.symlink_to(self.capture)
        with self.assertRaises(ValueError):
            intake.evidence(self.root)
        (self.root / "native-review.json").write_text('{"private_name": 1, "private_name": 2}')
        with self.assertRaises(ValueError):
            intake.evidence(self.root)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            intake.main(
                [
                    "review",
                    "--root",
                    str(self.root),
                    "--index-list",
                    str(self.listing),
                    "--standing",
                    str(self.standing),
                    "--output",
                    str(self.root / "out"),
                ]
            )
        self.assertNotIn("private_name", stderr.getvalue())
        self.assertNotIn(str(self.root), stderr.getvalue())
