"""Small property enumerations for independent, non-executable field review."""

import itertools
import unittest

from formacad.fcl.fusion import MODELS
from formacad.fcl.worksheet import forced, worksheet


class WorksheetTest(unittest.TestCase):
    def test_all_three_by_three_matchings(self):
        for mask in range(512):
            edges = {i: [j for j in range(3) if mask & 1 << (3 * i + j)] for i in range(3)}
            sets = []
            for proposed in itertools.product(*[[None, *items] for items in edges.values()]):
                pairs = {(i, v) for i, v in enumerate(proposed) if v is not None}
                if len({v for _, v in pairs}) == len(pairs):
                    sets.append(pairs)
            size = max(map(len, sets))
            common = set.intersection(*(s for s in sets if len(s) == size))
            self.assertEqual(forced(edges), dict(common))

    def test_duplicate_and_dependency(self):
        text = "Plate. Width 6 cm. Plate length is twice plate width. Thickness 8 mm. Plate thickness 11 mm."
        result = worksheet(text)
        fields = {r["field"]: r for r in result["fields"]}
        self.assertEqual(fields["width"]["suggestion"], "60")
        self.assertEqual(fields["length"]["suggestion"], "width*2")
        self.assertEqual(fields["thickness"]["state"], "ambiguous")
        self.assertNotIn("suggestion", fields["thickness"])
        self.assertEqual(result["status"], "review only")
        self.assertFalse(result["approved"])
        self.assertFalse({"key", "line", "geometry"} & result.keys())

    def test_delta_and_order_are_not_independent_sizes(self):
        for phrase in (
            "For plate width go 3 mm above the pocket diameter.",
            "Widths and lengths are respectively 12 mm and 35 mm.",
            "Leave 4 mm of material under the pocket.",
        ):
            out = worksheet("Plate. " + phrase)
            self.assertFalse(any("suggestion" in r for r in out["fields"]))

    def test_majority_cannot_add_value(self):
        draft = "spindle shaft=20@2 seat=14@1 hub=60@1 face=30@1 key=5@1 gap=0.1@3 end"
        report = worksheet(
            "Spindle. Shaft diameter 20 mm. Bore and keyway clearance 0.1 mm.",
            dict.fromkeys(MODELS, draft),
        )
        fields = {r["field"]: r for r in report["fields"]}
        self.assertEqual(fields["shaft"]["support"], 3)
        self.assertEqual(set(k for k, r in fields.items() if "suggestion" in r), {"shaft"})
