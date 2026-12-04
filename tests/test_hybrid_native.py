import json
from pathlib import Path
import tempfile
import unittest

from cadbench.design import build
from cadbench.hybrid_geometry import compile_graph
from cadbench.hybrid_native import export, graph_digest, run
from cadbench.phase1 import fingerprint


def plate():
    return compile_graph(
        "plate @0 @1 @2 pocket @3 @4 yholes @3 studs @5 @4".split(), [84, 60, 12, 6, 3, 4]
    )


class NativeBatchTests(unittest.TestCase):
    def test_one_and_immediate_reopen(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "one"
            result = export(plate(), out)
            self.assertTrue(result["ok"], result)
            self.assertEqual(len(result["checks"]), 1)
            self.assertEqual(result["native_sha256"], fingerprint(out / "part.FCStd"))
            with self.assertRaises(FileExistsError):
                export(plate(), out)

    def test_cached_references_and_isolated_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            g = plate()
            refs = root / "refs"
            patches = [{"p0": 90}, {"p4": 4}]
            rows = []
            for name in ("wrong_hash", "wrong_shape", "good"):
                folder = refs / name
                folder.mkdir(parents=True)
                hashes = []
                for i, patch in enumerate([None, *patches]):
                    shape, _ = build(g, patch if name != "wrong_shape" or i != 2 else None)
                    file = folder / ("nominal.brep" if i == 0 else f"edit-{i - 1}.brep")
                    shape.exportBrep(str(file))
                    hashes.append(fingerprint(file))
                if name == "wrong_hash":
                    hashes[0] = "0" * 64
                rows.append(
                    dict(
                        id=name,
                        graph=g,
                        graph_sha256=graph_digest(g),
                        edits=patches,
                        brep_sha256=hashes,
                    )
                )
            out = root / "batch"
            summary = run(rows, out, jobs=1, refs=refs)
            self.assertEqual(
                (summary["passed"], summary["failed"], summary["checks"], summary["edits"]),
                (1, 2, 3, 2),
            )
            records = list(map(json.loads, (out / "records.jsonl").read_text().splitlines()))
            self.assertEqual([r["id"] for r in records], [r["id"] for r in rows])
            self.assertIn("changed reference BREP", records[0]["error"])
            self.assertIn("edit-1.step", records[1]["error"])
            self.assertTrue(records[2]["ok"])
            self.assertEqual([c["edit"] for c in records[2]["checks"]], [{}, *patches])

    def test_invalid_edits_and_ids(self):
        with tempfile.TemporaryDirectory() as d:
            g = plate()
            for ids in [["../x"], ["same", "same"], []]:
                with self.assertRaises(ValueError):
                    run([dict(id=i, graph=g) for i in ids], Path(d) / "bad")
            for i, patch in enumerate([{"unknown": 1}, {"p0": 84}, {"p4": 12}]):
                result = export(g, Path(d) / str(i), [patch])
                self.assertFalse(result["ok"], result)

    def test_equal_volume_can_still_change_geometry(self):
        # An enlarged through hole removes exactly the material added to
        # four studs of the same diameter, each a quarter of the plate height.
        g = compile_graph("plate @0 @1 @2 bore @3 studs @3 @4".split(), [80, 60, 12, 6, 3])
        with tempfile.TemporaryDirectory() as d:
            result = export(g, Path(d) / "equal", [{"p3": 7}])
            self.assertTrue(result["ok"], result)
            a, b = result["checks"]
            self.assertAlmostEqual(a["volume_mm3"], b["volume_mm3"], places=6)
