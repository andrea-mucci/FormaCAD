import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cadbench import intake24 as i, organic16_demo as demo


def fixture():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype="<f4")
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype="<u2")
    raw = points.tobytes() + faces.tobytes()
    g = dict(
        asset=dict(version="2.0"),
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0, translation=[42, 0, 0])],
        meshes=[dict(primitives=[dict(attributes=dict(POSITION=0), indices=1)])],
        accessors=[
            dict(bufferView=0, componentType=5126, count=4, type="VEC3"),
            dict(bufferView=1, componentType=5123, count=12, type="SCALAR"),
        ],
        bufferViews=[dict(buffer=0, byteLength=48), dict(buffer=0, byteOffset=48, byteLength=24)],
        buffers=[dict(byteLength=len(raw), uri="sample.bin")],
    )
    return g, raw


def source(root):
    d = root / "sample"
    d.mkdir()
    scene, raw = fixture()
    b = json.dumps(scene).encode()

    def info(name, data):
        return dict(
            url=i.FILES + "1k/sample/" + name, size=len(data), md5=hashlib.md5(data).hexdigest()
        )

    evidence = dict(
        asset="sample",
        name="Sample",
        authors={"Test artist": "All"},
        revision="a" * 40,
        scene=info("sample.gltf", b),
        buffer=info("sample.bin", raw),
    )
    e = json.dumps(evidence).encode()
    for name, data in [("scene.gltf", b), ("mesh.bin", raw), ("evidence.json", e)]:
        (d / name).write_bytes(data)
    return dict(
        asset="sample",
        node=0,
        family="tetra",
        approved=True,
        license=i.CC0,
        license_source=i.SITE + "license",
        retrieved_utc="2026-01-01T00:00:00Z",
        evidence_sha256=i.o.digest(e),
        scene_sha256=i.o.digest(b),
        buffer_sha256=i.o.digest(raw),
    )


class Intake24(unittest.TestCase):
    def test_axes_and_bounds(self):
        g, raw = fixture()
        t = i.triangles(g, raw, 0)
        np.testing.assert_allclose(t.max((0, 1)), [1000, 0, 2000])
        self.assertAlmostEqual(i.mesh.inspect(t)[0]["volume_mm3"], 1e9)
        with self.assertRaises(ValueError):
            i.triangles(g, raw, -1)
        g["bufferViews"][0]["byteLength"] = 47
        with self.assertRaises(ValueError):
            i.triangles(g, raw, 0)
        g["bufferViews"][0]["byteLength"] = 48
        g["nodes"][0]["scale"] = [2, 2, 2]
        with self.assertRaises(ValueError):
            i.triangles(g, raw, 0)

    def test_private_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            review = source(p)
            with self.assertRaises(ValueError):
                i.candidate(p, dict(review, approved=False))
            with self.assertRaises(ValueError):
                i.candidate(p, dict(review, evidence_sha256="b" * 64))
            row = demo.fixture(p, "old", demo.pod(5) * [1, 1, 0.1])
            demo.manifest(p, [row])
            d = p / "bounded"
            i.o.build(p / "inventory.jsonl", d)
            out = p / "batch"
            self.assertEqual(i.prepare(p, [review], [d], out)["accepted"], 1)
            x, y = i.load(out, [d])
            self.assertEqual(x.shape, (1, 2, 2, 8, 18))
            self.assertEqual(y.shape, (1, 8, 2))
            with self.assertRaisesRegex(ValueError, "different exclusion"):
                i.load(out, [])
            with self.assertRaisesRegex(ValueError, "no eligible"):
                i.prepare(p, [review], [out / "release/bounded"], p / "duplicate")
            self.assertFalse((p / "duplicate").exists())
            (out / "release/original/ph-sample-0/mesh.bin").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed original"):
                i.load(out, [d])
