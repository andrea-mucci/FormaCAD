import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadbench import intake39 as m
from tests.test_intake32 import review, evidence, tetra
from tests.test_segment35 import record


class ChildLabels(unittest.TestCase):
    def test_octant_order_and_roundtrip(self):
        fine = np.zeros((2, 4, 8), bool)
        fine[1, 0, 1] = True
        self.assertEqual(m.pack(fine)[0, 0, 0], 32)
        fine = np.random.default_rng(39).random((4, 8, 16)) > 0.5
        np.testing.assert_array_equal(m.unpack(m.pack(fine)), fine)
        with self.assertRaises(ValueError):
            m.pack(fine[:-1])
        with self.assertRaises(ValueError):
            m.unpack(fine)

    def test_tied_scanlines_need_cross_axis_agreement(self):
        tri = m.read_mesh(tetra([1, 2, 3]), ".stl")
        center = np.array([0.5, 1, 1.5])
        real = m.generate26.raster
        calls = []

        def tied(*args):
            calls.append(args)
            if len(calls) == 1:
                raise ValueError("unpaired surface crossings")
            return real(*args)

        used = []
        with patch.object(m.generate26, "raster", side_effect=tied):
            mask = m.raster(tri, center, np.array([2.0, 3.0, 4.0]), 17, fallback=used)
        self.assertEqual(used, [17])
        np.testing.assert_array_equal(mask, real(*calls[1]))
        blank = np.zeros((3,) * 3, bool)
        fail = ValueError("unpaired surface crossings")
        with patch.object(m.generate26, "raster", side_effect=[fail, blank, ~blank, blank]):
            with self.assertRaisesRegex(ValueError, "inconsistent parity"):
                m.raster(tri, center, 4.0, 3)
        with patch.object(m.generate26, "raster", side_effect=ValueError("work limit")):
            with self.assertRaisesRegex(ValueError, "work limit"):
                m.raster(tri, center, 4.0, 3)

    def test_invisible_wall_and_vanishing_cavity(self):
        coarse = np.zeros((5, 5, 5), bool)
        fine = np.zeros((10, 10, 10), bool)
        fine[5] = True
        result = m.audit(coarse, m.pack(fine))
        self.assertEqual(result["missed"], 25)
        self.assertEqual(result["missed_children"], 100)
        self.assertEqual(result["gated"], [0, 0, 0])
        self.assertEqual(result["fine"], [1, 0, 0])
        fine[:] = True
        fine[4, 4, 4] = False
        result = m.audit(~coarse, m.pack(fine))
        self.assertEqual(result["missed"], 1)
        self.assertEqual(result["fine"], [1, 0, 1])
        self.assertEqual(result["gated"], [1, 0, 0])

    def test_separate_terms_and_groups(self):
        for train in (True, False):
            a, b = record(train), record(train)
            for i, r in enumerate((a, b)):
                r.update(project_id=i, creator_id=i)
                r["rights"]["acquisition"] = "allow"
            b["rights"]["license"] = "MIT"
            with patch.object(m.pairs33, "records", return_value=[(a, "a"), (b, "b")]):
                if train:
                    with self.assertRaisesRegex(ValueError, "separate training"):
                        m.cohort(None, train=True)
                    a["rights"]["license"] = "MIT"
                    self.assertEqual(len(m.cohort(None, train=True)), 2)
                else:
                    self.assertEqual(len(m.cohort(None, train=False)), 2)
                    b["creator_id"] = a["creator_id"]
                    with self.assertRaisesRegex(ValueError, "evaluation group"):
                        m.cohort(None, train=False)
                with self.assertRaisesRegex(ValueError, "ineligible"):
                    m.cohort(None, train=not train)

    def test_export_replays_evidence(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            policy = p / "policy.json"
            m.o.write(
                policy,
                dict(
                    publishers={"prusa3d": "training", "VoronDesign": "evaluation_only"},
                    licenses={m.o.digest(b"fixture"): "MIT"},
                ),
            )
            history = []
            for role, dims in (("training", [1, 1, 1]), ("evaluation_only", [1, 2, 6])):
                source = p / ("in-" + role)
                source.mkdir()
                raw = tetra(dims)
                item = review(raw, role)
                item["aliases"] = []
                evidence(p, item)
                (source / "part.stl").write_bytes(raw)
                (source / "part.license").write_bytes(b"fixture")
                m.o.write(source / "part.json", item)
                root = p / role
                if not history:
                    m.intake32._publish(
                        source,
                        role,
                        history,
                        root,
                        set(),
                        [],
                        policy=json.loads(policy.read_bytes()),
                    )
                else:
                    m.intake32.freeze(
                        source, role, history, root, p, policy=json.loads(policy.read_bytes())
                    )
                    args = (root, p, policy, history, role)
                    out = p / "labels"
                    self.assertEqual(m.build(*args, out), 1)
                    manifest = json.loads((out / "manifest.json").read_bytes())
                    self.assertTrue(manifest["supervision_only"])
                    self.assertEqual(manifest["role"], role)
                    row = manifest["rows"][0]
                    with np.load(out / row["file"], allow_pickle=False) as labels:
                        self.assertEqual(m.unpack(labels["children128"]).shape, (128,) * 3)
                        self.assertEqual(
                            row["to64"], m.audit(labels["coarse"], labels["children64"])
                        )
                    next((root / "reviews").glob("*.license")).write_bytes(b"bad")
                    with self.assertRaises(ValueError):
                        m.build(*args, p / "bad")
                    self.assertFalse((p / "bad").exists())
                history.append(root / "bounded")
