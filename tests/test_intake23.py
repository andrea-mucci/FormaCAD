import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from cadbench import intake23 as i, organic16_demo as demo
from tests.test_intake22 import fixture


def torus():
    u, v = np.mgrid[:20, :12]
    a, b = u * np.pi / 10, v * np.pi / 6
    r = 4 + np.cos(b)
    p = np.stack((r * np.cos(a), r * np.sin(a), np.sin(b)), -1)
    q = np.roll(p, -1, axis=0)
    s, t = np.roll(p, -1, axis=1), np.roll(q, -1, axis=1)
    return np.stack([p, q, t, p, t, s], 2).reshape(-1, 3, 3)


def candidate(root, n, tri):
    root.mkdir()
    row, page = fixture(root)
    key = f"commons-{n}"
    raw = demo.encode(tri, "binary")
    url = i.prior.SITE + f"wiki/File:fixture{n}.stl"
    sha = i.o.digest(raw)
    row.update(
        asset_id=key, project_id=f"commons-page-{n}", source=url, sha256=sha, path=f"mesh/{key}.stl"
    )
    (root / row["path"]).write_bytes(raw)
    page["pageid"] = n
    digest = hashlib.sha1(raw).hexdigest()
    page["imageinfo"][0].update(sha1=digest, size=len(raw), descriptionurl=url)
    row["evidence"].update(source=url, source_sha1=digest, source_sha256=sha)
    demo.manifest(root, [row])
    i.o.write(root / "historical-evidence.json", {key: page})


class Intake23(unittest.TestCase):
    def test_sections_and_genus(self):
        self.assertEqual(i.topology(demo.pod(4))["z_loops"], [1] * 16)
        ring = i.topology(torus())
        self.assertEqual(ring["genus"], 1)
        self.assertEqual(ring["z_loops"], [2] * 16)
        side = i.topology(np.roll(torus(), -1, axis=2))
        self.assertEqual(side["genus"], 1)
        self.assertEqual(set(side["z_loops"]), {1, 2})
        with self.assertRaises(ValueError):
            i.topology(torus()[1:])

    def test_incremental_and_protection(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            source = p / "other"
            source.mkdir()
            row = demo.fixture(source, "old", demo.pod(6) * [1, 1, 0.1])
            row.update(creator_id="other", creator_credit="Other")
            demo.manifest(source, [row])
            d = source / "bounded"
            i.o.build(source / "inventory.jsonl", d)
            candidate(p / "first", 1, demo.pod(4))
            candidate(p / "next", 2, torus())
            old = p / "old"
            i.prior.prepare(p / "first", [d], old)
            out = p / "out"
            with self.assertRaisesRegex(ValueError, "missing earlier protected"):
                i.extend(p / "next", old, [], out)
            result = i.extend(p / "next", old, [d], out)
            self.assertEqual((result["new"], result["retained"]), (1, 1))
            self.assertEqual(result["genus"], {0: 1, 1: 1})
            candidate(p / "repeat", 3, torus() * 2)
            with self.assertRaisesRegex(ValueError, "no new distinct"):
                i.extend(p / "repeat", out, [d], p / "failed")
            self.assertFalse((p / "failed").exists())
            (old / "release/historical-evidence.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "prior review changed"):
                i.verified(old)
