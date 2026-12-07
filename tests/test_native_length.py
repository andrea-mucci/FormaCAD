import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from formacad.eval import native_release as release, native_length as study, real
from formacad.models import pad_length


def capture(length):
    rng = np.random.default_rng(9)
    depth = rng.normal(12, 0.10, (3, 64, 64))
    mask = np.ones_like(depth, dtype=bool)
    return dict(
        depth_mm=depth + length,
        negative_depth_mm=depth.copy(),
        mask=mask,
        negative_mask=mask.copy(),
    )


class NativeStudy(unittest.TestCase):
    def test_alias_bridge_and_duplicates(self):
        records = [
            dict(keys={"a", "p"}, profile="p"),
            dict(keys={"b", "p"}, profile="p"),
            dict(keys={"b", "c"}),
            dict(keys={"c"}, profile="q"),
            dict(keys={"d"}, profile="s"),
            dict(keys={"e"}, profile="t"),
        ]
        kept = release.partition(records, {"a"})
        self.assertEqual({x["profile"] for x in kept}, {"s", "t"})
        rows = release.partition(records, set())
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["split"], rows[1]["split"])
        self.assertIn(
            "sample", release.tokens("https://raw.githubusercontent.com/Sample/test/main")
        )
        with self.assertRaises(ValueError):
            release.partition(records, {"a", "d"})

    def test_no_origin_or_missing_cap_shortcut(self):
        obs = capture(5)
        values, _ = pad_length.readings(obs)
        np.testing.assert_allclose(values, 5)
        obs["depth_mm"] -= 100
        obs["negative_depth_mm"] -= 100
        np.testing.assert_allclose(pad_length.readings(obs)[0], values)
        obs["negative_mask"][:] = False
        with self.assertRaises(ValueError):
            pad_length.readings(obs)

    def test_review_requires_both_pinned_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "source").write_bytes(b"source")
            (root / "terms").write_bytes(b"terms")
            row = dict(
                approved=True,
                creator="a",
                aliases=[],
                project="b",
                revision="a" * 40,
                source_url="https://example.org/file",
                license="test",
                path="source",
                license_path="terms",
                sha256=real.digest(b"source"),
                license_sha256=real.digest(b"terms"),
            )
            self.assertIn("a", release.reviewed(row, root))
            for bad in (dict(approved=1), dict(license=""), dict(aliases="a")):
                with self.assertRaises(ValueError):
                    release.reviewed(dict(row, **bad), root)
            (root / "terms").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                release.reviewed(row, root)

    @patch.object(study, "persist", return_value={})
    @patch.object(study.native_pad, "verify_edit")
    def test_replay_failures_and_separation(self, verify, persist):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = []
            for i, split in enumerate(("train", "test", "test", "test")):
                key = real.digest(str(i).encode())
                path = root / (key + ".npz")
                np.savez(path, **capture(5))
                cases.append(
                    dict(
                        split=split,
                        group=str(i),
                        profile=key,
                        recipe=dict(length_mm=5),
                        capture=None if i == 2 else real.file_hash(path),
                    )
                )
            manifest = root / "release.json"
            data = dict(schema="nominal-pad-v1", physical=False, cases=cases)
            real.write(manifest, data)
            digest = real.file_hash(manifest)
            output = root / "study"
            summary = study.run(root, digest, output)
            self.assertEqual(study.run(root, digest, output, True), summary)
            for result in summary["results"].values():
                self.assertEqual(result["missing_rear_refused"], 2)
                self.assertEqual(result["group_interval_95"], [[0] * 3] * 2)
                for arm in result["arms"].values():
                    self.assertEqual((arm["success"], arm["attempts"]), (2, 3))
            verify.side_effect = ValueError()
            self.assertFalse(study.score(dict(length_mm=5), 5)["success"])
            verify.side_effect = None
            self.assertFalse(study.score(dict(length_mm=5), 5.48)["success"])
            with self.assertRaises(ValueError):
                study.load(root, "bad")
            cases[-1]["group"] = "0"
            manifest.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                study.load(root, real.file_hash(manifest))
            cases[-1]["group"] = "3"
            manifest.write_text(json.dumps(data))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                study.load(root, real.file_hash(manifest))

    def test_static_release_to_paired_images(self):
        from zipfile import ZipFile
        from tests.test_native_pad import circle, with_profile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            terms = root / "terms"
            terms.write_text("fixture")
            rows = []
            for i in range(3):
                path = root / f"{i}.FCStd"
                with ZipFile(path, "w") as archive:
                    archive.writestr("Document.xml", with_profile(circle(0, 3 + i)))
                rows.append(
                    dict(
                        creator=str(i),
                        project=f"group{i}",
                        aliases=[],
                        approved=True,
                        revision="a" * 40,
                        source_url=f"https://example.org/{i}",
                        license="fixture",
                        path=path.name,
                        sha256=real.file_hash(path),
                        license_path=terms.name,
                        license_sha256=real.file_hash(terms),
                    )
                )
            source = root / "sources.json"
            real.write(source, rows)
            real.write(root / "panel.json", dict(sources=["fixed"]))
            protected = dict(
                provenance=dict(creator_id="0"), mesh=dict(normalized_sha256="protected")
            )
            output = root / "release"
            with (
                patch.object(real, "frozen"),
                patch.object(real, "inventory", return_value=([protected], ["fixed"])),
            ):
                counts = release.freeze(source, real.file_hash(source), None, root, output)
            self.assertEqual(counts["protected_features"], 1)
            train, test = study.load(output, real.file_hash(output / "release.json"))
            self.assertEqual((len(train), len(test)), (1, 1))
            self.assertIsNotNone(test[0][1])
            files = study.persist(root / "predicted", test[0][0]["recipe"], 6, False)
            self.assertEqual(
                files, study.persist(root / "predicted", test[0][0]["recipe"], 6, True)
            )
            self.assertEqual(len(files), 4)
            manifest = output / "release.json"
            keys = release.previous(source, manifest, real.file_hash(manifest))
            self.assertIn("group0", keys)
            self.assertIn("profile:" + test[0][0]["profile"], keys)
            with self.assertRaises(ValueError):
                release.previous(source, manifest, "changed")
            with (
                patch.object(real, "frozen"),
                patch.object(real, "inventory", return_value=([protected], ["fixed"])),
            ):
                with self.assertRaises(ValueError):
                    release.freeze(
                        source,
                        real.file_hash(source),
                        None,
                        root,
                        root / "repeat",
                        [(source, manifest, real.file_hash(manifest))],
                    )
