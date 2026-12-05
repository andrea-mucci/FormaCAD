from pathlib import Path
import tempfile
import unittest
import json

import numpy as np

from cadbench import geometry27 as g


class Geometry(unittest.TestCase):
    def test_one_plane_floor(self):
        p = np.zeros((64,) * 3)
        p[:, 6:58, 6:58] = 1
        p[1:, 25:39, 25:39] = 0
        with tempfile.TemporaryDirectory() as t:
            report, meshes = g.generate(p, [0, 1, 2], [64, 64, 64], {}, {}, Path(t))
            json.dumps(report)
            self.assertIn("fine", meshes, report)
            self.assertEqual(report["genus"]["fine"], 0)
            self.assertEqual(report["bands"]["cuts"][:2], [0, 1])
            self.assertTrue((Path(t) / "fine/part.step").exists())

    def test_horizontal_tunnel(self):
        p = np.zeros((64,) * 3)
        p[:, 6:58, 6:58] = 1
        p[15:48, 20:44, :] = 0
        with tempfile.TemporaryDirectory() as t:
            report, _ = g.generate(p, [0, 0, 0], [64] * 3, {}, {}, Path(t))
            self.assertEqual(report["candidate"], "fine", report)
            self.assertEqual(report["genus"]["fine"], 1)
            self.assertEqual(report["tunnel_votes"], [1] * 5)

    def test_connection_change_without_count_change(self):
        a = np.zeros((2, 20, 20), bool)
        a[:, 2:7, 2:7] = True
        a[:, 10:15, 10:15] = True
        b = a.copy()
        # A narrow finger now reaches the second lower island, without
        # merging the two upper islands or losing their dominant overlaps.
        b[1, 4:11, 5] = True
        b[1, 10, 5:11] = True
        b[1, 11, 10] = False
        b[1, 10, 11] = False
        self.assertEqual(g.generate25.signature(b[1]), (2, 0))
        g.verify_contacts(a, a)
        with self.assertRaisesRegex(ValueError, "changed branch"):
            g.verify_contacts(a, b)

    def test_unsupported_disconnected(self):
        p = np.zeros((64,) * 3)
        p[:, 6:18, 6:18] = p[:, 30:42, 30:42] = 1
        with tempfile.TemporaryDirectory() as t:
            report, meshes = g.generate(p, [0] * 3, [1] * 3, {}, {}, Path(t))
            self.assertFalse(meshes)
            self.assertEqual(report["action"], "ask")
            self.assertTrue(report["topology_disagreement"])
            self.assertEqual(list(Path(t).iterdir()), [])

    def test_tunnel_support_breaks_volume_tie(self):
        p = np.ones((16,) * 3, bool)
        votes = [0, 0, 0, 0, None]
        profiles = np.asarray([g.signatures(p)])
        a = g.rank(p, p, 0, votes, profiles)
        b = g.rank(p, p, 1, votes, profiles)
        self.assertGreater(a["score"], b["score"])
