import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from cadbench import corpus35, tools34
from cadbench.affine import expand_parameters
from cadbench.unified_geometry import compile_graph


class CorpusTests(unittest.TestCase):
    def test_grouping_and_linked_edits(self):
        rows = list(corpus35.examples())
        self.assertEqual(rows, list(corpus35.examples()))
        self.assertEqual(len(rows), len({tools34.encode(r["request"]) for r in rows}))
        splits = {}
        valid_parameters = set()
        for row in rows:
            q = row["request"]
            kinds = tuple(f["kind"] for f in q["features"])
            for key in (row["family"], kinds):
                self.assertEqual(splits.setdefault(key, row["split"]), row["split"])
            params = row["family"], tools34.encode(q["parameters"]), len(q["edits"])
            if row["valid"]:
                valid_parameters.add(params)
                compile_graph(q)
                initial = expand_parameters(q)
                widened, resized = [expand_parameters(q, edit) for edit in q["edits"]]
                self.assertGreater(widened["pitch"], initial["pitch"])
                self.assertTrue(any(resized[k] != initial[k] for k in q["relations"]))
            else:
                self.assertIn(params, valid_parameters)
                self.assertRegex(
                    corpus35._expected_error(q),
                    "Cyclic|exterior finish|inside outer|overlapping inner",
                )
        self.assertEqual(set(splits.values()), {"train", "test"})

    def test_runtime_failure_is_quarantined(self):
        row = next(r for r in corpus35.examples() if not r["valid"])

        def unavailable(request, folder):
            folder.mkdir()
            trace = dict(accepted=None, attempts=[dict(status="execution_error")])
            tools34.save(folder / "trace.json", trace)
            (folder / "build-1.log").write_text("missing runtime")
            return trace

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(corpus35.native34, "execute", unavailable),
            patch.object(corpus35, "examples", return_value=[row]),
        ):
            root = Path(tmp) / "data"
            summary = corpus35.collect(root, 1)
            self.assertEqual(summary["mismatches"], 1)
            self.assertEqual((root / "train.jsonl").read_text(), "")
            mismatch = json.loads((root / "mismatches.jsonl").read_text())
            self.assertFalse(mismatch["matched"])
            self.assertEqual(mismatch["trace_sha256"], tools34.digest(root / mismatch["trace"]))
            with self.assertRaises(FileExistsError):
                corpus35.collect(root, 1)

    def test_verified_partition_only_and_changed_log(self):
        row = next(r for r in corpus35.examples() if not r["valid"])
        request = row["request"]

        def rejected(target, folder):
            folder.mkdir()
            event = dict(
                tool="unified_native",
                proposal=target,
                directory="attempt-1",
                status="execution_error",
                action="stop_for_review",
            )
            trace = dict(
                schema=tools34.SCHEMA,
                policy="reviewed_native_v1",
                target=target,
                accepted=None,
                attempts=[event],
            )
            tools34.save(folder / "trace.json", trace)
            (folder / "build-1.log").write_text(corpus35._expected_error(target))
            return trace

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(corpus35.native34, "execute", rejected),
            patch.object(corpus35, "examples", return_value=[row]),
        ):
            root = Path(tmp) / "data"
            corpus35.collect(root, 1)
            (root / "test.jsonl").write_text("must never be read")
            ((entry, trace),) = corpus35.verified(root, "train")
            self.assertEqual(trace["target"], request)
            self.assertTrue(entry["matched"])
            (root / "000/build-1.log").write_text("missing runtime")
            with self.assertRaisesRegex(ValueError, "rejection"):
                corpus35.verified(root, "train")
