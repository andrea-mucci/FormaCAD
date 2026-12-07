"""The split, six-ray camera grids and exact replay are part of the experiment."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from formacad.data import camera, programs
from formacad.kernel import program


class CompositionSampler(unittest.TestCase):
    def test_holdouts_are_exclusive_and_cover_all_five_conditions(self):
        for i in range(300):
            code = programs.compose(2_000_000 + i, held=True)
            self.assertEqual(programs.holdouts(code), (programs.HOLDOUTS[i % 5],))
        # An additional pattern is still one cut. A second matching holdout
        # cannot accidentally enter a single-condition evaluation group.
        code = [
            ["box", 100, 100, 40],
            ["blind", "top", 0, 0, 8, 5],
            ["pocket", "top", 12, 10, 5, 7, 4],
            ["countersink", "top", 26, 0, 5, 0, 9, 3],
            ["circular", 5],
            ["move", 0, 0, 0],
        ]
        self.assertEqual(programs.holdouts(code), programs.HOLDOUTS[2:])
        code.insert(-1, ["blind", "right", 0, 0, 5, 8])
        self.assertEqual(programs.holdouts(code), ("box-countersink", "circular-five"))

    def test_independent_compositions_cover_full_training_marginals(self):
        counts = Counter()
        edges, faces, repeats = set(), set(), set()
        multiple_patterns = free_line = off_axis = small = wide = shallow = deep = False
        ordered = set()
        for i in range(4000):
            code = programs.compose(i)
            self.assertFalse(programs.holdouts(code))
            cuts = [row for row in code if row[0] in program.CUTS]
            counts[len(cuts)] += 1
            edges.add((bool(cuts), sum(row[0] in program.EDGES for row in code)))
            multiple_patterns |= sum(row[0] in program.PATTERNS for row in code) > 1
            for row in code:
                if row[0] in program.PATTERNS:
                    repeats.add(tuple(row[:2]))
                if row[0] == "linear":
                    free_line |= row[2] != 0 and row[3] != 0
            for row in cuts:
                faces.add((row[0], row[1]))
                off_axis |= abs(row[2]) > 30 and abs(row[3]) > 10
                if row[0] == "blind" and row[1] == "top" and code[0][0] == "box":
                    _, width, length, height = code[0]
                    small |= row[4] < 6
                    wide |= row[4] > 0.40 * min(width, length)
                    shallow |= row[5] < 4
                    deep |= row[5] > 0.9 * height
            if programs.legacy_envelope(code):
                if code[0][0] == "revolve":
                    ordered.add("pedestal")
                elif len(cuts) > 1:
                    ordered.add("multiple")
                elif cuts[0][0] in ("blind", "through") and cuts[0][2:4] == [0, 0]:
                    ordered.add("centered")
        self.assertEqual(ordered, {"pedestal", "multiple", "centered"})
        self.assertEqual(set(counts), set(range(5)))
        self.assertEqual(edges, {(b, n) for b in (False, True) for n in range(3)})
        self.assertEqual(faces, {(kind, face) for kind in program.CUTS for face in program.FACES})
        self.assertEqual(
            repeats,
            {("linear", n) for n in range(2, 6)} | {("circular", n) for n in (3, 4, 6, 7, 8)},
        )
        self.assertTrue(all((multiple_patterns, free_line, off_axis, small, wide, shallow, deep)))

    def test_two_native_grids_and_exact_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            programs._write((root, 0, 1))
            codes, views = next(programs.shards(root))
            recipe, tri = programs.sample(0)
            self.assertEqual(codes, [recipe])
            high = programs.capture(tri, 0, resolution=128)
            self.assertEqual(
                camera.camera_digest(high),
                camera.camera_digest({k: v[0] for k, v in views.items()}),
            )
            low = programs.capture(tri, 0, resolution=64)
            np.testing.assert_array_equal(high["center_mm"], low["center_mm"])
            self.assertAlmostEqual(float(high["pitch_mm"]) * 126, float(low["pitch_mm"]) * 62)
            for side, obs in ((64, low), (128, high)):
                path = root / "capture.npz"
                np.savez(path, **obs)
                self.assertEqual(
                    camera.camera_digest(camera.read_observation(path, allow_high_resolution=True)),
                    camera.camera_digest(obs),
                )
                if side == 128:
                    with self.assertRaisesRegex(ValueError, "legacy camera grid"):
                        camera.read_observation(path)
                camera.measure(obs)
                self.assertEqual(obs["negative_mask"].shape, (3, side, side))
            with self.assertRaises(ValueError):
                camera.validate_observation(
                    dict(
                        high,
                        negative_mask=low["negative_mask"],
                        negative_depth_mm=low["negative_depth_mm"],
                    )
                )
            with self.assertRaises(ValueError):
                programs.capture(tri, 0, resolution=512)
