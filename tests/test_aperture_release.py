"""Both pose labels and the original program order must match the trained release."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.eval import scan_frame
from formacad.kernel import program
from scripts import check_aperture_release as release


class PoseRelease(unittest.TestCase):
    @staticmethod
    def archive(**arrays):
        stream = BytesIO()
        np.savez(stream, **arrays)
        return stream.getvalue()

    def make_shard(self):
        programs, meshes, lengths, labels = [], [], [], []
        for i in range(release.readable.SHARD):
            code = [["box", 40 + i, 52, 16], ["yaw", 2.0], ["move", i * 0.25, 4, -3]]
            tri = program.triangles(code)
            programs.append(json.dumps(code))
            meshes.append(tri)
            lengths.append(json.dumps([len(tri)]))
            labels.append(
                [
                    json.dumps(scan_frame.label(code, *scan_frame.pose(tri, [i, j])))
                    for j in range(2)
                ]
            )
        original = self.archive(
            program=programs, clean_triangles=np.concatenate(meshes), sizes=lengths
        )
        return (
            original,
            labels,
            [release.common.signature(json.loads(code)).hex() for code in programs],
        )

    def test_reprojects_fields_and_placement_of_both_poses(self):
        original, labels, _ = self.make_shard()
        valid = release.check_pair(original, self.archive(program=labels), 0)
        self.assertEqual(
            (valid["designs"], valid["poses"], valid["byte_exact_labels"]), (64, 128, 128)
        )
        for index, field in ((0, 1), (-2, 1), (-1, 1)):
            altered = [pair.copy() for pair in labels]
            modified = json.loads(altered[52][1])
            modified[index][field] += 0.01
            altered[52][1] = json.dumps(modified)
            with self.assertRaisesRegex(ValueError, "pose or operations differ"):
                release.check_pair(original, self.archive(program=altered), 0)

    def test_release_certificate_rejects_reordered_design_index(self):
        original, labels, signatures = self.make_shard()
        with (
            TemporaryDirectory() as tmp,
            patch.object(release, "COUNT", 64),
            patch.object(release.select_robust, "training", return_value="checkpoint-release"),
        ):
            root = Path(tmp)
            for name, data in (("original", original), ("train", self.archive(program=labels))):
                folder = root / name
                folder.mkdir()
                shard = folder / "shard-000000.npz"
                shard.write_bytes(data)
                sha = release.common.digest(shard)
                (folder / "manifest-64.json").write_text(json.dumps([dict(start=0, sha256=sha)]))
            release.run(root, root / "original")
            source = root / "original"
            checked = root / "checks" / "shard-000000.json"
            index = root / "checks" / "training.json"
            for altered in (False, True):
                checked.write_text(
                    json.dumps(
                        dict(
                            sha=release.common.digest(source / "shard-000000.npz"),
                            signatures=signatures[::-1] if altered else signatures,
                        )
                    )
                )
                index.write_text(
                    json.dumps(
                        dict(
                            manifest=release.common.digest(source / "manifest-64.json"),
                            shards={"shard-000000": release.common.digest(checked)},
                        )
                    )
                )
                if altered:
                    with self.assertRaisesRegex(ValueError, "signature order"):
                        release.verify(root)
                else:
                    self.assertEqual(len(release.verify(root)), 64)
