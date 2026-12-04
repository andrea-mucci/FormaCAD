import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cadbench.coverage_survey import survey


class CoverageTests(unittest.TestCase):
    def test_hash_check_and_no_source_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            marker = root / "marker"
            script = root / "example.py"
            inventory = root / "inventory.jsonl"
            script.write_text(f"import cadquery as cq\nopen({str(marker)!r}, 'w').close()\n")
            data = script.read_bytes()
            inventory.write_text(
                json.dumps(
                    dict(
                        source="cadquery",
                        path=script.name,
                        bytes=len(data),
                        sha256=hashlib.sha256(data).hexdigest(),
                    )
                )
            )
            result = survey(inventory, {"cadquery": root})
            self.assertEqual(result["verified_input_hashes"], 1)
            self.assertEqual(result["summary"]["cadquery"]["rejected"], 1)
            self.assertFalse(marker.exists())
            script.write_bytes(data.replace(b"marker", b"marked"))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                survey(inventory, {"cadquery": root})

    def test_new_matches_have_no_previous_grade(self):
        from unittest.mock import patch
        from cadbench.compare_coverage import paired, summarize

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            records = []
            for i, name in enumerate(("old.py", "new.py")):
                records.append(dict(source="cadquery", path=name, sha256=name, status="translated"))
                dest = root / "converted" / f"{i:05d}"
                dest.mkdir(parents=True)
                (dest / "record.json").write_text(
                    json.dumps(dict(sha256=name, grade="A", tested_patches=[]))
                )
            current = dict(inventory_sha256="same", records=records)
            previous = dict(current, records=[records[0], dict(records[1], status="rejected")])
            with patch("cadbench.compare_coverage.geometry_groups", return_value=[]):
                self.assertEqual(
                    summarize(
                        root,
                        records,
                        paired(previous, current),
                        current,
                        {("cadquery", "old.py"): "A"},
                    ),
                    0,
                )
            report = json.loads((root / "comparison.json").read_text())
            group = report["groups"]["all"]
            self.assertEqual(group["previous_grades"], {"A": 1})
            self.assertEqual(group["new_matches"], ["new.py"])
            self.assertIsNone(report["records"][1]["previous_grade"])
