"""Self-contained examples of a nominal match with different edit behavior."""

import json
import unittest

from formacad.eval.fcl_pairs import score

REQUEST = "Plate with a centered round pocket; length 90 mm; width 40 mm; thickness 12 mm; pocket diameter 15 mm; pocket depth "
GRAPH = "plate length=90 width=40 thickness=12 pocket diameter=15 depth="
REFS = {"length": 2, "width": 3, "thickness": 4, "diameter": 5, "depth": 6}


class ContrastTest(unittest.TestCase):
    def test_equal_values(self):
        a = dict(text=REQUEST + "6 mm", line=GRAPH + "6", refs=REFS)
        b = dict(
            text=REQUEST + "is half the plate thickness", line=GRAPH + "thickness/2", refs=REFS
        )
        tally = score([json.dumps(dict(a=a, b=b))])["relationships"]
        self.assertEqual((tally["pairs"], tally["both"]), (1, 1))
        self.assertEqual(tally["swapped_wrong"], 0)

    def test_unsupported(self):
        a = dict(text=REQUEST + "7 mm", line=GRAPH + "7", refs=REFS)
        line = json.dumps(dict(a=a, b=a["text"].replace("centered", "off center")))
        self.assertEqual(score([line])["operations"]["both"], 1)
        with self.assertRaises(ValueError):
            score([line, line])
        with self.assertRaises(ValueError):
            score([line, '{"a":1,"a":2}'])
