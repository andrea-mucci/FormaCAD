import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy import ndimage

from formacad.data import axial_examples, camera, programs
from formacad.kernel import axial_program, compound_stock, pedestal, program


class TypedPrograms(unittest.TestCase):
    def test_old_solids_reopen_and_pass_original_geometry_checks(self):
        with TemporaryDirectory() as temp:
            for i, (source, check) in enumerate(
                (
                    (axial_examples.recipe("train", 0), axial_program.check_shape),
                    (compound_stock.example(3), compound_stock.check_shape),
                    (
                        dict(
                            schema=pedestal.SCHEMA,
                            center=[1, -2, 11],
                            width=44,
                            height=22,
                            upper_diameter=19,
                            lower_height=10,
                        ),
                        pedestal.check,
                    ),
                )
            ):
                code = program.from_legacy(source)
                check(source, program.roundtrip(code, Path(temp) / f"{i}.step"))

    def test_all_faces_tools_patterns_and_placements(self):
        stock = ["box", 80, 80, 60]
        move = ["move", 9, -4, 41]
        cuts = [
            ["blind", "top", 0, 0, 11, 8],
            ["through", "bottom", 0, 0, 11],
            ["counterbore", "left", 0, 0, 8, 0, 14, 4],
            ["countersink", "right", 0, 0, 8, 18, 14, 4],
            ["point", "front", 0, 0, 8, 18],
            ["pocket", "back", 0, 0, 8, 10, 15],
        ]
        cases = [[stock, cut, move] for cut in cuts] + [
            [
                ["polygon", 7, 90, 42],
                ["draft", 2],
                ["chamfer", "top", 1],
                ["slot", "bottom", -12, 0, 17, 7, 8],
                ["linear", 2, 24, 0],
                ["yaw", -15],
                move,
            ],
            [
                ["cylinder", 72, 32],
                ["fillet", "bottom", 2],
                ["through", "top", 14, 0, 8],
                ["circular", 4],
                ["yaw", 15],
                move,
            ],
        ]
        with TemporaryDirectory() as temp:
            for i, code in enumerate(cases):
                with self.subTest(i=i):
                    shape = program.roundtrip(code, Path(temp) / f"{i}.step")
                    self.assertTrue(shape.isValid())
                    if i < len(cuts):
                        self.assertLess(shape.Volume(), 80 * 80 * 60)
                    if i == len(cases) - 1:
                        self.assertEqual(sum(f.geomType() == "CYLINDER" for f in shape.Faces()), 5)

    def test_reject_bad_types_order_bounds_and_no_op(self):
        for row in [
            ["polygon", True, 10, 4],
            ["circular", 3],
            ["yaw", 17.01],
            ["yaw", float("nan")],
            ["blind", "top", 0, 0, 8],
            ["through", "side", 0, 0, 8],
            ["blind", "top", 90, 0, 5, 4],
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                program.build([["box", 40, 40, 30], row, ["move", 0, 0, 0]])

    def test_held_combinations_and_marginals(self):
        seen = set()
        for i in range(2000):
            ops = {row[0] for row in program.validate(programs.compose(i))}
            self.assertFalse(any(set(pair) <= ops for pair in programs.HELD))
            seen.update(ops)
        self.assertEqual(seen, set(program.SPEC))
        for index, pair in enumerate(programs.HELD):
            recipe, tri = programs.sample(index, held=True)
            self.assertTrue(set(pair) <= {row[0] for row in recipe})
            self.assertEqual(tri.shape[1:], (3, 3))

    def test_paired_sensor_randomization_and_patch_loss(self):
        params = np.array([programs.settings(i) for i in range(512)])
        low, high = np.array([0.05, 0.02, 0, 0]), np.array([0.5, 0.15, 2, 1])
        self.assertTrue(((params >= low) & (params <= high)).all())
        self.assertTrue(((np.ptp(params, axis=0) / (high - low)) > 0.95).all())
        mask = np.ones((3, 64, 64), bool)
        programs._drop(mask, 0.10, np.random.default_rng(1))
        for plane in mask:
            self.assertEqual((~plane).sum(), 410)
            regions, _ = ndimage.label(~plane)
            self.assertGreaterEqual(np.bincount(regions.ravel())[1:].max(), 130)
        tri = program.triangles(programs.compose(1))
        a, b, c = [programs.capture(tri, 10, s) for s in (0.1, 0.3, 0.5)]
        for obs in (a, b, c):
            self.assertEqual(set(obs), set(camera.CAMERA_FIELDS))
            camera.validate_observation(obs)
        for prefix in camera.VIEWS:
            key = prefix + "depth_mm"
            np.testing.assert_array_equal(a[prefix + "mask"], c[prefix + "mask"])
            np.testing.assert_allclose(a[key] + c[key], 2 * b[key], atol=1e-5)
            self.assertAlmostEqual((c[key] - a[key])[a[prefix + "mask"]].std(), 0.4, delta=0.025)

    def test_private_shard_integrity(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            item = programs._write((root, 0, 2))
            (root / "manifest-0-2.json").write_text(json.dumps([item]))
            self.assertEqual(programs.verify(root, 2)["valid"], 2)
            recipes, views = next(programs.shards(root))
            self.assertEqual(len(recipes), 2)
            self.assertEqual(set(views), set(camera.CAMERA_FIELDS))
            with next(root.glob("*.npz")).open("ab") as stream:
                stream.write(b"x")
            with self.assertRaisesRegex(ValueError, "changed shard"):
                programs.verify(root, 2)
