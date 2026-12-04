from pathlib import Path
import tempfile
import unittest

from cadbench.hybrid import patch, describe
from cadbench.hybrid_data import normalize, measurement, samples, check
from cadbench.hybrid_eval import admitted, read, RESULTS, nearest, retrieval, score


class HybridPipelineTests(unittest.TestCase):
    def test_units_and_ambiguity(self):
        self.assertEqual(
            normalize("Disk 2 inches across, 0.75cm thick. Bore 3.25 mm."),
            ("disk @0 across @1 thick bore @2", [50.8, 7.5, 3.25]),
        )
        self.assertEqual(measurement("0.125 in"), 3.175)
        for bad in [
            "-5 mm",
            "- 5 mm",
            "3.2.1 mm",
            "1/8 in",
            "2 x 3 mm",
            "2e2 mm",
            "0 mm",
            "5 ft",
            "@2 4 mm",
            "1 mm " * 10,
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize(bad)
        self.assertEqual(patch("Set @1 to 2 cm", [30, 8]), {"p1": 20})
        for cmd in ["Set @2 to 1 cm", "Set @0 to 30 mm", "Set @0 to 3", "Set @0 to 1 mm and 3 mm"]:
            with self.assertRaises(ValueError):
                patch(cmd, [30, 8])

    def test_split_and_review(self):
        rows = list(samples())
        self.assertEqual(len(rows), 2664)
        families = {
            s: {r["family"] for r in rows if r["split"] == s}
            for s in ("train", "validation", "dimensions", "wording", "test")
        }
        self.assertEqual(len(families["train"]), 112)
        self.assertFalse(families["train"] & (families["test"] | families["validation"]))
        self.assertFalse(families["validation"] & families["test"])
        self.assertEqual(families["dimensions"], families["train"])
        texts = {r["text"] for r in rows if r["split"] == "train"}
        self.assertFalse(any(r["text"] in texts for r in rows if r["split"] in ("test", "wording")))
        with self.assertRaises(ValueError):
            admitted(b"unreviewed", read(RESULTS / "review.json"))

    def test_equal_volume_edit_and_wrong_axis(self):
        r = next(r for r in samples() if r["id"] == "p00130")
        with tempfile.TemporaryDirectory() as tmp:
            result = check((Path(tmp), r))
            a, b = result["checks"]
            self.assertAlmostEqual(a["volume"], b["volume"], places=6)
            self.assertNotEqual(*result["brep_sha256"])
            self.assertIn("@3", describe(r["tokens"], r["values"])[2])
            # A different recipe must be checked geometrically.
            other = [("xposts" if t == "studs" else t) for t in r["tokens"]]
            self.assertFalse(score(other, r, Path(tmp) / "refs" / r["id"])["both"])
            self.assertFalse(score(["plate"], r, Path(tmp))["grammar"])

    def test_retrieval_only_uses_prompt_and_slot_count(self):
        a, b = list(samples())[:2]
        db = retrieval([a])
        self.assertEqual(nearest(db, dict(a, tokens=b["tokens"])), a["tokens"])
        self.assertEqual(nearest(db, dict(a, values=[])), [])
