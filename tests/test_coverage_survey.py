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
