import json
from pathlib import Path
import tempfile
import unittest

import torch

from cadbench import form17 as f

RECIPE = dict(
    profile="pear", texture="twisted", width_mm=46, height_mm=78, relief=0.13, phase=0.0, sectors=24
)


class Forms(unittest.TestCase):
    def test_roundtrip_and_suggestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "part"
            report = f.build(RECIPE, root)
            self.assertTrue(report["checked"])
            self.assertEqual(json.loads((root / "recipe.json").read_text()), RECIPE)
            result = f.rank(sample=root / "surface.npz")
            self.assertTrue(result["review_required"])
            self.assertEqual(result["matches"][0]["profile"], "pear")
            with self.assertRaises(FileExistsError):
                f.build(RECIPE, root)

    def test_dimensions_and_unknowns(self):
        for changes in [
            dict(profile="unknown"),
            dict(height_mm=-1),
            dict(width_mm=True),
            dict(sectors=1000),
            dict(phase=float("nan")),
            dict(extra="bad"),
        ]:
            with self.assertRaises(ValueError):
                f.triangles(dict(RECIPE, **changes))
        with self.assertRaises(ValueError):
            f.rank(text="an unrecognized object")
        with self.assertRaises(ValueError):
            f.rank(text="pear", sample="unused")

    def test_text_review(self):
        old = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            result = f.rank(text="a tall twisted pear")
            self.assertEqual(result["recognized_terms"], ["pear", "tall", "twisted"])
            match = result["matches"][0]
            self.assertEqual((match["profile"], match["texture"]), ("pear", "twisted"))
        finally:
            torch.set_num_threads(old)
