import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from cadbench import corpus


class CorpusTests(unittest.TestCase):
    def test_sampling_uses_path_order_hash_and_fixed_revisions(self):
        def blob(path):
            return dict(type="blob", mode="100755", path=path, size=3, sha="1" * 40)

        rows = [blob(f"{corpus.FAMILIES[0]}/{i}.FcStd") for i in range(18)]
        tree = dict(
            sha=corpus.REV,
            tree=rows
            + [
                dict(blob("outside.FCStd"), size=3),
                dict(rows[0], mode="120000"),
                dict(rows[1], size=2_000_001),
            ],
        )
        sample = corpus.select(tree)
        self.assertEqual(len(sample), 16)
        self.assertEqual(sample, corpus.select(dict(tree, tree=rows[::-1])))
        self.assertTrue(all(not r["training_approved"] for r in sample))
        with self.assertRaises(ValueError):
            corpus.select(dict(tree, truncated=True))
        with self.assertRaises(ValueError):
            corpus.select_cq(tree)
        cq = corpus.select_cq(
            dict(sha=corpus.CQ_REV, tree=[blob("examples/one.py"), blob("tests/two.py")])
        )
        self.assertEqual([r["path"] for r in cq], ["examples/one.py"])

    def test_offline_cache_requires_both_hashes_and_never_runs_sources(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(corpus, "download") as network:
            root = Path(tmp)
            marker = root / "executed"
            data = f"open({str(marker)!r},'w').close()".encode()
            blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            r = dict(
                path="examples/one.py",
                repository=corpus.CQ_REPO,
                revision=corpus.CQ_REV,
                git_blob=blob,
                sha256=corpus.digest(data),
                bytes=len(data),
                source="cadquery",
                family="test",
            )
            with self.assertRaisesRegex(ValueError, "incomplete"):
                corpus.fetch(root, [r], offline=True)
            (root / blob).write_bytes(data)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                corpus.fetch(root, [dict(r, sha256="0" * 64)], offline=True)
            corpus.fetch(root, [r], offline=True)
            specs = corpus.prepare(root, root / "run")
            self.assertEqual(Path(specs[0]["source"]).read_bytes(), data)
            self.assertFalse(marker.exists())
            (root / blob).write_bytes(b"x" * len(data))
            with self.assertRaisesRegex(ValueError, "Git object"):
                corpus.fetch(root, [r], offline=True)
            network.assert_not_called()

    def test_overlap_is_recorded_and_excluded(self):
        rows = [dict(path=p, sha256=h) for p, h in [("a", "old"), ("b", "new"), ("c", "new")]]
        self.assertEqual(
            [(a, p) for _, a, p in corpus.distinct(rows, {"old": "prior"})],
            [("overlap", "prior"), ("evaluate", None), ("duplicate", "b")],
        )

    def test_metadata_is_separate_from_repository_license(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.FCStd"
            with ZipFile(path, "w") as z:
                z.writestr(
                    "Document.xml",
                    '<Document><Properties><Property name="License"><String value="Other"/></Property></Properties><Objects><Object type="Part::Box"/></Objects></Document>',
                )
            info = corpus.document_info(path)
            self.assertEqual(info["declared_license"], "Other")
            self.assertEqual(info["object_types"], {"Part::Box": 1})
            with ZipFile(path, "w") as z:
                z.writestr("Document.xml", "<!DOCTYPE Document><Document/>")
            self.assertEqual(corpus.document_info(path), {"metadata_error": "ValueError"})

    def test_published_evidence_is_paired_and_evaluation_only(self):
        import json

        folder = corpus.ROOT / "results/phase1-corpus"
        inventory = folder / "inventory.jsonl"
        rows = corpus.read_rows(inventory)
        original = {
            r["sha256"] for r in corpus.read_rows(corpus.ROOT / "results/sources/inventory.jsonl")
        }
        self.assertTrue(
            all(
                action == "evaluate"
                for _, action, _ in corpus.distinct(rows, dict.fromkeys(original))
            )
        )
        self.assertTrue(all(r["training_approved"] is False for r in rows))
        for name in ("baseline", "report", "scenes", "companions"):
            report = json.loads((folder / f"{name}.json").read_text())
            self.assertEqual(report["inventory_sha256"], corpus.digest(inventory.read_bytes()))
            records = report["records"]
            self.assertTrue(all(r["training_approved"] is False for r in records))
            if name == "companions":
                self.assertEqual(report["passed"], sum(r["passed"] for r in records))
                continue
            self.assertEqual(
                [(r["path"], r["sha256"]) for r in records],
                [(r["path"], r["sha256"]) for r in rows],
            )
            for kind, summary in report["by_source"].items():
                sample = [r for r in records if r["source"] == kind]
                self.assertEqual(summary["evaluated"], len(sample))
                self.assertEqual(summary["translated"], sum(r["translated"] for r in sample))
                if name != "scenes":
                    self.assertEqual(summary, corpus.counts(sample))
