import tempfile
from pathlib import Path
import unittest
from cadbench.fixtures import write_json
from cadbench.milestones import combine
from cadbench.phase1 import fingerprint


class JoinedEvidenceTests(unittest.TestCase):
    def test_count_scene_once_and_require_each_instance_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "sample"
            folder.mkdir()
            identity = dict(path="sample.py", sha256="source")
            inv = dict(inventory_sha256="same")
            write_json(
                root / "coverage.json",
                dict(**inv, records=[dict(**identity, status="rejected", source="cadquery")]),
            )
            for name in ("comparison", "roundtrip", "qualification"):
                write_json(root / (name + ".json"), dict(**inv, records=[]))
            write_json(
                folder / "scene.json",
                dict(sha256="source", kind="rigid", parts=[dict(name=n) for n in "ab"]),
            )
            for name in ("scene.FCStd", "nominal.step"):
                (folder / name).write_bytes(b"fixture")
            checks = [
                dict(component=n, state=s, format=f, relative_difference=0, max_bound_error_mm=0)
                for n in "ab"
                for s in ("nominal", "move")
                for f in ("native", "step")
            ]
            row = dict(
                **identity,
                kind="rigid",
                components=2,
                checks=checks,
                native_sha256=fingerprint(folder / "scene.FCStd"),
                step_sha256=fingerprint(folder / "nominal.step"),
            )

            def run():
                write_json(root / "report.json", dict(**inv, records=[row]))
                return combine(root, root)

            self.assertEqual(run()["matched"], 1)
            last = checks.pop()
            with self.assertRaisesRegex(ValueError, "missing scene"):
                run()
            checks.append(last)
            (folder / "scene.FCStd").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed export"):
                run()
