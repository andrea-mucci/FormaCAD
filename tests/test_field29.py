import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

from cadbench import field29 as f, field29_eval, generate26
from cadbench.organic16_mesh import read_mesh


class ConnectedField(unittest.TestCase):
    def test_simple_matches_independent_local_labels(self):
        rng = np.random.default_rng(29)
        masks = rng.random((256, 3, 3, 3)) < rng.random((256, 1, 1, 1))
        expected = []
        for mask in masks:
            air = ~mask
            air[1, 1, 1] = False
            material = mask & np.isin(f.DISTANCE.reshape(3, 3, 3), [1, 2])
            labels = ndi.label(material)[0].ravel()[f.DISTANCE == 1]
            expected.append(
                len(set(labels) - {0}) == 1 and ndi.label(air, np.ones((3,) * 3))[1] == 1
            )
        np.testing.assert_array_equal(
            f.simple(np.array([f.bits(m.ravel()) for m in masks])), expected
        )

    def test_bridge_tunnel_cavity_and_boundary(self):
        a = np.zeros((10,) * 3, bool)
        a[0:5, 1:5, 1:5] = True
        a[:5, 2, 2] = False
        a[5:10, 5:10, 5:10] = True
        a[7, 7, 7] = False
        a[4, 4, 5] = True
        a[4, 5, 5] = True
        self.assertEqual(f.signature(a), [1, 1, 1])
        target = a.copy()
        target[4, 4, 5] = False
        target[7, 7, 7] = True
        target[2, 2, 2] = True
        target[0, 9, 9] = True
        target[0, 0, 1] = True
        expected = a.copy()
        expected[0, 0, 1] = True
        np.testing.assert_array_equal(f.project(a, target), expected)

    def test_parallel_projection(self):
        rng = np.random.default_rng(2829)
        for _ in range(12):
            a, b = rng.random((2, 8, 8, 8)) < 0.4
            c = f.project(a, b)
            self.assertEqual(f.signature(c), f.signature(a))
            self.assertTrue(np.all((c == a) | (a != b)))
            np.testing.assert_array_equal(f.project(c, b), c)

    def test_refine(self):
        p = np.zeros((3,) * 3)
        p[1, 1, 1] = 1
        ids = np.array([0, 13, 14])
        children = np.zeros((3, 2, 2, 2))
        children[0, 0, 0, 0] = 1
        children[2] = 1
        scores, info = f.refine(p, ids, children)
        self.assertEqual(scores.shape, (6,) * 3)
        self.assertEqual(info["topology"], [1, 0, 0])
        self.assertGreater(info["blocked"], 0)
        self.assertGreater(info["flips"], 0)
        with self.assertRaises(ValueError):
            f.refine(p, ids, children * np.nan)

    def test_surface_frame_cavities_contacts_stl(self):
        p = np.zeros((10,) * 3, bool)
        p[:6, 1:5, 3:7] = True
        p[2, 3, 5] = False
        p[6, 5, 5] = True
        center, span = np.array([3.0, 8.0, 1.0]), np.array([10.0, 30.0, 40.0])
        mesh = f.surface(p, center, span)
        self.assertEqual(f.signature(p), [2, 0, 1])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "preview.stl"
            f.write_stl(path, mesh)
            with self.assertRaises(FileExistsError):
                f.write_stl(path, mesh)
            restored = read_mesh(path.read_bytes(), ".stl")
            np.testing.assert_array_equal(generate26.raster(restored, center, span, 10), p)
            with self.assertRaises(ValueError):
                f.write_stl(path, mesh + 1e12)
        with self.assertRaises(ValueError):
            f.surface(~np.ones_like(p), center, span)

    def test_subdivision_and_surface_denominator(self):
        p = np.random.default_rng(44).random((8,) * 3) < 0.5
        c, s = np.zeros(3), np.ones(3)
        mesh = f._surface(p, c, s, True)
        np.testing.assert_array_equal(generate26.raster(mesh, c, s, 8), p)
        rows = [dict(queries=10, metrics={"surface": {"iou": 0.3}}), dict(queries=20, metrics={})]
        report = field29_eval.summarize(rows)
        self.assertEqual(report["methods"]["surface"], dict(count=1, iou=0.3))
        self.assertEqual(report["mean_queries"], 15)

    def test_shell_validator_rejects_open_pinched_or_inward(self):
        xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        labels = np.zeros(4, int)
        f.check_shells(xyz, faces, labels, 0)
        with self.assertRaisesRegex(ValueError, "open"):
            f.check_shells(xyz, faces[:-1], labels, 0)
        with self.assertRaisesRegex(ValueError, "orientation"):
            f.check_shells(xyz, faces[:, ::-1], labels, 0)
        pinched = np.where(faces == 0, 0, faces + 3)
        with self.assertRaisesRegex(ValueError, "nonmanifold"):
            f.check_shells(
                np.vstack([xyz, -xyz[1:]]), np.vstack([faces, pinched]), np.zeros(7, int), 0
            )

    def test_oblique_perforated_sheet(self):
        z, x, y = np.indices((24,) * 3)
        sheet = (abs(2 * z - x - y) <= 2) & (((x - 12) ** 2 + (y - 12) ** 2) > 9)
        self.assertEqual(f.signature(sheet), [1, 1, 0])
        target = sheet.copy()
        target[:, :, 7] = False
        target[12, 12, 12] = True
        projected = f.project(sheet, target)
        self.assertEqual(f.signature(projected), [1, 1, 0])
        self.assertFalse(projected[12, 12, 12])
        self.assertLess((projected != target).sum(), (sheet != target).sum())
