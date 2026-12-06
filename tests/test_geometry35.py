import json
from pathlib import Path
import tempfile
import unittest

from cadbench import geometry35 as g, joint30, organic28


class GeometryStudy(unittest.TestCase):
    def test_matched_small_run(self):
        def sample(index):
            recipe = organic28.design(index)
            _, arrays = organic28.sample(recipe)
            return joint30.observe(arrays)[0].numpy(), recipe

        splits = dict(train=[sample(0), sample(1)], cal=[sample(3100000)], novel=[sample(3200000)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            args = (splits, None, root, [37], "cpu")
            with self.assertRaisesRegex(ValueError, "nested"):
                g.study(*args, counts=(1, 3), updates=1)
            report = g.study(*args, counts=(1, 2), updates=1)
            self.assertEqual(json.loads((root / "summary.json").read_text()), report)
            self.assertEqual([r["train"] for r in report["runs"]], [1, 2])
            for row in report["runs"]:
                self.assertEqual(row["calibrated"]["trials"], 10)
                self.assertEqual(row["without_oblique"]["shapes"], 1)
                self.assertTrue(0 <= row["full"]["iou48"] <= 1)
            longer = g.study(
                splits,
                None,
                root / "longer",
                [37],
                "cpu",
                counts=(1, 2),
                updates=1,
                extended_only=True,
            )
            self.assertEqual(longer["updates"], 2)
            self.assertEqual([(r["source"], r["train"]) for r in longer["runs"]], [("extended", 2)])
            fresh = g.fresh_rows(splits, 1)
            with self.assertRaisesRegex(ValueError, "repeated"):
                g.fresh_rows(dict(train=fresh), 1)
            self.assertEqual(len(g.replay(fresh, report, None, root)["runs"]), 2)
            report["runs"][0]["sha256"] = "invalid"
            with self.assertRaisesRegex(ValueError, "changed"):
                g.replay(fresh, report, None, root)
            with self.assertRaises(FileExistsError):
                g.study(*args, counts=(1, 2), updates=1)
