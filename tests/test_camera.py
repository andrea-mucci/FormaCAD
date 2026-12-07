"""Freeze pre-consolidation fingerprints and reject malformed archives before allocation."""

from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from formacad.cli import axial_draft, measured_draft
from formacad.data import axial_examples, camera, opposing


class CameraTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "capture.npz"
        self.front = dict(
            center_mm=np.array([7.0, -4.0, 12.0], dtype="<f8"),
            pitch_mm=np.array(0.8, dtype="<f8"),
            mask=np.ones((3, 64, 64), bool),
            depth_mm=np.full((3, 64, 64), 15.0, dtype="<f8"),
        )

    def test_legacy_contract(self):
        self.assertIs(measured_draft.read_observation, camera.read_observation)
        self.assertIs(axial_draft.read_observation, camera.read_axial)
        self.assertIs(axial_examples.validate_observation, camera.validate_axial)
        self.assertIs(opposing.camera_digest, camera.camera_digest)
        self.assertIs(opposing.measure, camera.measure)
        for extras, expected, spans, center in [
            (
                {},
                "1ca1e2c27407a9658b379d4a35e22e27c9666345f5d58bf45172f85435256470",
                [40.6] * 3,
                [1.7, -9.3, 6.7],
            ),
            (
                dict(negative_mask=self.front["mask"], negative_depth_mm=-self.front["depth_mm"]),
                "905cefc96ec1a2115bec7f17da4ab4bbb1f7c285069d9cb8a1367074cbf3fbba",
                [30.0] * 3,
                [7.0, -4.0, 12.0],
            ),
        ]:
            # Ignored surface samples must never be interpreted by the depth reader.
            np.savez_compressed(self.path, **self.front, **extras, normals=np.array([None], object))
            obs = camera.read_observation(self.path)
            self.assertEqual(set(obs), self.front.keys() | extras.keys())
            self.assertEqual(camera.camera_digest(obs), expected)
            np.testing.assert_allclose(camera.measure(obs), (spans, center))

    def test_forged_header_rejected_before_load(self):
        stream = BytesIO()
        np.lib.format.write_array_header_1_0(
            stream, dict(descr="<f8", fortran_order=False, shape=(2**35,))
        )
        valid = BytesIO()
        np.save(valid, self.front["center_mm"])
        for payload in (stream.getvalue(), valid.getvalue()[:-1], valid.getvalue() + b"x"):
            with ZipFile(self.path, "w") as archive:
                archive.writestr("center_mm.npy", payload)
            with (
                patch.object(np, "load", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                camera.read_observation(self.path)

    def test_rejects_pickle_duplicates_unexpected_fields_and_oversize(self):
        for bad in (
            dict(center_mm=np.array([None] * 3, object)),
            dict(program=1),
            dict(negative_mask=self.front["mask"]),
        ):
            np.savez(self.path, **(self.front | bad))
            with self.assertRaises(ValueError):
                camera.read_observation(self.path)
        with ZipFile(self.path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("mask.npy", bytes(2**20 + 1))
        with self.assertRaises(ValueError):
            camera.read_observation(self.path)
        np.savez(self.path, **self.front)
        with ZipFile(self.path, "a") as archive, self.assertWarns(UserWarning):
            archive.writestr("mask.npy", b"duplicate")
        with self.assertRaises(ValueError):
            camera.read_observation(self.path)

    def test_masked_depth_checked_before_unprojection(self):
        self.front["mask"][0, 0, 0] = False
        np.savez(self.path, **self.front)
        with self.assertRaises(ValueError):
            camera.read_axial(self.path, rays_only=True)
