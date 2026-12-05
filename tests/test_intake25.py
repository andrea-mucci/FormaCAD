import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from cadbench import intake25 as i, organic16_demo as demo
from tests.test_intake24 import fixture


def glb(external=False):
    g, b = fixture()
    if not external:
        del g["buffers"][0]["uri"]
    g["nodes"][0]["rotation"] = [0, 0, 1, 0]
    scene = json.dumps(g).encode()
    scene += b" " * (-len(scene) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, len(scene) + len(b) + 28, len(scene), b"JSON")
        + scene
        + struct.pack("<I4s", len(b), b"BIN\0")
        + b
    )


def review(raw):
    k = "00000000-0000-0000-0000-000000000001"
    package = "3d_package:" + k
    url = i.HOST + "content/document/" + package + "/resources/example.glb"
    resource = dict(
        type="3D mesh",
        url=url,
        attributes=[dict(UNITS="m", FILE_TYPE="glb", DRACO_COMPRESSED=False)],
    )
    media = dict(
        id=package,
        type="3d_voyager",
        content=i.HOST + "voyager/" + package,
        usage=dict(access="CC0"),
        resources=[resource],
    )
    desc = dict(
        record_ID="fixture",
        data_source="fixture",
        title=dict(content="Synthetic example"),
        online_media=dict(media=[media]),
    )
    record = dict(
        content=dict(indexedStructured=dict(tax_class=["Bivalvia"]), descriptiveNonRepeating=desc)
    )
    return dict(
        approved=True,
        package_id=k,
        record=record,
        catalog_revision="a" * 40,
        mesh_url=url,
        retrieved_utc="2026-01-01T00:00:00Z",
        sha256=i.o.digest(raw),
        derived_sha256=i.o.digest(i.simplify(i.triangles(raw))),
    )


class Intake25(unittest.TestCase):
    def test_embedded_rotated_geometry(self):
        raw = glb()
        tri = i.triangles(raw)
        np.testing.assert_allclose(tri.min((0, 1)), [-1000, -3000, -2000])
        for invalid in (raw[:-1], glb(True), raw + b"x"):
            with self.assertRaises(ValueError):
                i.triangles(invalid)

    def test_package_permission(self):
        raw = glb()
        r = review(raw)
        for update in (dict(approved=1), dict(sha256="0" * 64), dict(mesh_url=r["mesh_url"] + "x")):
            with self.assertRaises(ValueError):
                i.metadata(dict(r, **update), raw)
        media = r["record"]["content"]["descriptiveNonRepeating"]["online_media"]["media"][0]
        media["usage"]["access"] = "unknown"
        with self.assertRaisesRegex(ValueError, "CC0"):
            i.metadata(r, raw)

    def test_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            raw = glb()
            r = review(raw)
            (p / "raw").mkdir()
            (p / "raw" / (r["package_id"] + ".glb")).write_bytes(raw)
            old = demo.fixture(p, "old", demo.pod(5) * [1, 1, 0.1])
            demo.manifest(p, [old])
            d = p / "bounded"
            i.o.build(p / "inventory.jsonl", d)
            out = p / "batch"
            self.assertEqual(i.prepare(p, [r], [d], out)["accepted"], 1)
            self.assertEqual(i.load(out, [d])[0].shape, (1, 2, 2, 8, 18))
            (out / "release/original" / ("si-" + r["package_id"]) / "source.glb").write_bytes(
                b"tampered"
            )
            with self.assertRaisesRegex(ValueError, "changed original"):
                i.load(out, [d])
