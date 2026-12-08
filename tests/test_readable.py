"""Contracts for readable CAD labels, independent scans and executable prefixes."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from formacad.data import camera, mesh_io, programs, readable
from formacad.kernel import program
from scripts import generate_readable as writer


MOVE = ["move", 0, 0, 0]


class Readable(unittest.TestCase):
    def test_faces_and_turning_preserve_solid(self):
        for old, new in (("bottom", "top"), ("left", "right"), ("back", "front")):
            code = [["box", 60, 60, 30], ["through", old, -7, 4, 5], ["linear", 2, 10, 2], MOVE]
            normalized = readable.canonical(code)
            self.assertEqual(normalized[1], ["through", new, -7, 4, 5])
            self.assertEqual(code[1][1], old)
            self.assertLess(program.build(code).cut(program.build(normalized)).Volume(), 1e-6)
        for stock in (["cylinder", 60, 30], ["revolve", 60, 30, 39, 12]):
            code = [
                stock,
                ["counterbore", "bottom", -7, 4, 5, 0, 7, 3],
                ["linear", 2, 10, 2],
                ["yaw", 13],
                MOVE,
            ]
            normalized = readable.canonical(code)
            self.assertEqual(normalized[1][1], "bottom")
            self.assertEqual(len(normalized), 4)
            self.assertEqual(normalized, readable.canonical(normalized))
            self.assertLess(program.build(code).cut(program.build(normalized)).Volume(), 1e-6)
            for cut in (["slot", "top", 0, 0, 10, 6, 5], ["through", "right", 0, 0, 7]):
                with self.assertRaises(ValueError):
                    readable.canonical([stock, cut, ["yaw", 13], MOVE])

    def test_nonrectangular_through_reversal_preserves_material_both_ways(self):
        for stock in (["polygon", 7, 60, 30], ["cylinder", 60, 30], ["revolve", 60, 30, 39, 12]):
            for face in ("bottom", "left", "back"):
                code = [stock, ["through", face, -7, 4, 5], ["linear", 2, 10, 2], MOVE]
                first = program.build(code)
                other = program.build(readable.canonical(code))
                self.assertLess(first.cut(other).Volume(), 1e-6)
                self.assertLess(other.cut(first).Volume(), 1e-6)

    def test_checked_stock_and_every_ordered_prefix_rebuild_independently(self):
        # This stream exposed an invalid stock repaired by a later Boolean.
        code, meshes, _ = readable._sample(430)
        stock, groups, pose = readable.split(code)
        self.assertEqual(len(meshes), len(groups) + 1)
        for i in range(len(groups) + 1):
            program.build(stock + readable._flatten(groups[:i]) + pose)

    def test_blind_floor_and_all_pattern_copies_are_protected(self):
        stock = [["box", 60, 60, 20]]
        limits = np.array([[-30, -30, -10], [30, 30, 10]])
        occupied = readable.separated(
            stock, limits, [["blind", "top", -10, 0, 6, 18.5], ["linear", 2, 20, 0]], []
        )
        self.assertEqual(len(occupied), 2)
        for row in (
            ["blind", "bottom", 0, 0, 6, 18.51],
            ["pocket", "right", 0, 0, 8, 7, 59],
            ["through", "top", 10, 0, 4],
            ["blind", "bottom", 10, 0, 4, 1],
        ):
            with self.assertRaises(ValueError):
                readable.separated(stock, limits, [row], occupied)
        # A through pilot still has an annular shoulder.
        for kind in ("counterbore", "countersink"):
            with self.assertRaisesRegex(ValueError, "insufficient blind floor"):
                readable.separated(stock, limits, [[kind, "top", 0, 0, 4, 0, 8, 18.51]], [])
            readable.separated(stock, limits, [[kind, "top", 0, 0, 4, 0, 8, 18.5]], [])
        # A nominal envelope depth alone would miss this curved-wall breakout.
        with self.assertRaises(ValueError):
            readable.separated(
                [["cylinder", 60, 20]], limits, [["blind", "right", 20, 0, 5, 53]], []
            )

    def test_fast_common_frame_matches_independent_two_sided_raster(self):
        _, tri = readable.sample(0)
        obs = readable.clean(tri, 25)
        actual = camera.render(tri, obs)
        frame = dict(center_mm=np.zeros(3), extent_mm=[126 * float(obs["pitch_mm"])] * 3)
        for sign, prefix in ((1, ""), (-1, "negative_")):
            depth, mask, _ = mesh_io.depth_views(sign * (tri - obs["center_mm"]), frame, 128)
            if sign < 0:
                depth, mask = -depth[:, ::-1, ::-1], mask[:, ::-1, ::-1]
            np.testing.assert_array_equal(actual[prefix + "mask"], mask)
            np.testing.assert_allclose(actual[prefix + "depth_mm"], depth, atol=1e-5)

    def test_new_pose_noise_and_patch_per_presentation(self):
        _, tri = readable.sample(2)
        pair = [readable.clean(tri, [2, j]) for j in range(2)]
        before = [camera.camera_digest(obs) for obs in pair]
        self.assertNotEqual(*before)
        seen = set()
        poses = set()
        for j in range(12):
            obs, index = readable.present(pair, [571, j], return_index=True)
            poses.add(index)
            seen.add(camera.camera_digest(obs))
            for prefix in camera.VIEWS:
                src = pair[index][prefix + "mask"]
                dst = obs[prefix + "mask"]
                drop = 1 - dst.sum() / src.sum()
                self.assertTrue(0.019 <= drop <= 0.151)
                self.assertFalse((dst & ~src).any())
                change = (obs[prefix + "depth_mm"] - pair[index][prefix + "depth_mm"])[dst]
                self.assertTrue(0.045 < change.std() < 0.52)
        self.assertEqual(len(seen), 12)
        self.assertEqual(poses, {0, 1})
        self.assertEqual(before, [camera.camera_digest(obs) for obs in pair])

    def test_targets_are_split_safe_and_volume_ordered(self):
        for i in range(len(programs.HOLDOUTS)):
            code, _ = readable.sample(7000000 + i, held=True)
            self.assertEqual(programs.holdouts(code), (programs.HOLDOUTS[i],))
            self.assertEqual(code, readable.canonical(code))
        code, _ = readable.sample(1)
        stock, groups, pose = readable.split(code)
        base = program.build(stock + pose).Volume()
        full = program.build(code).Volume()
        last = float("inf")
        for i, group in enumerate(groups):
            alone = base - program.build(stock + group + pose).Volume()
            others = readable._flatten(groups[:i] + groups[i + 1 :])
            marginal = program.build(stock + others + pose).Volume() - full
            self.assertGreaterEqual(marginal, 0.9 * alone)
            self.assertLessEqual(alone, last + 1e-5)
            last = alone

    def test_temporary_generation_can_be_sealed_only_after_local_transfer(self):
        with TemporaryDirectory() as temp, patch.object(readable, "SHARD", 2):
            directory = Path(temp)
            writer.write(readable._path(directory, 0), writer.scans(0))
            argv = ["generate", temp, "--count", "2", "--workers", "1"]
            with (
                patch("sys.argv", argv + ["--shards-only"]),
                patch.object(writer.os, "umask"),
                patch.object(writer, "disable_crash_dumps"),
            ):
                writer.main()
            self.assertFalse(list(directory.glob("manifest*")))
            with (
                patch("sys.argv", argv),
                patch.object(writer.os, "umask"),
                patch.object(writer, "disable_crash_dumps"),
            ):
                writer.main()
            self.assertEqual(writer.verify(directory, 2)["designs"], 2)

    def test_private_shard_seal_and_lazy_prefix_replay(self):
        with TemporaryDirectory() as temp, patch.object(readable, "SHARD", 2):
            scans, prefix = Path(temp) / "scans", Path(temp) / "prefix"
            scans.mkdir()
            prefix.mkdir()
            for directory, source in ((scans, None), (prefix, scans)):
                values = writer.scans(0) if source is None else readable.prefix_arrays(source, 0)
                path = readable._path(directory, 0)
                writer.write(path, values)
                entry = dict(start=0, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                (directory / "manifest-2.json").write_text(json.dumps([entry]))
                self.assertEqual(writer.verify(directory, 2, source)["designs"], 2)
            records = readable.load(scans, 0)
            side = readable.load_prefix(prefix, 0)
            for (code, poses), states in zip(records, side, strict=True):
                stock, groups, pose = readable.split(code)
                self.assertEqual(len(states), len(groups) + 2)
                for i, (perturbed, target, pair) in enumerate(states[:-1]):
                    self.assertFalse(perturbed)
                    self.assertEqual(target, groups[i] if i < len(groups) else [])
                    tri = program.triangles(stock + readable._flatten(groups[:i]) + pose)
                    expected = camera.render(tri, poses[0])
                    actual = pair[0]()
                    np.testing.assert_allclose(actual["depth_mm"], expected["depth_mm"], atol=0.03)
                self.assertTrue(states[-1][0])
                camera.validate_observation(states[-1][2][1]())
            path = readable._path(scans, 0)
            path.write_bytes(hashlib.sha256(path.read_bytes()).digest())
            with self.assertRaisesRegex(ValueError, "changed shard"):
                writer.verify(scans, 2)


if __name__ == "__main__":
    unittest.main()
