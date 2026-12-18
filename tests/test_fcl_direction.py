import json
import unittest

from formacad.eval.fcl_direction import score
from tests.test_fcl_conversation import FIXED, ROLES


def pair():
    def row(source):
        other = "J" if source == "V" else "V"
        text = FIXED.replace(
            ROLES, f"Gear J has 27 teeth. Gear V has 31 teeth. {source} drives {other}"
        )
        return dict(
            text=text,
            line="transmission module=2 driver="
            + ("27 driven=31" if source == "J" else "31 driven=27")
            + " face=shaft shaft=14 key=module*2 gap=0.08 backlash=gap+0.14",
            refs=dict(
                module=2,
                driver=8 if source == "J" else 9,
                driven=9 if source == "J" else 8,
                face=7,
                shaft=3,
                key=4,
                gap=5,
                backlash=6,
            ),
        )

    return dict(a=row("J"), b=row("V"))


class DirectionTests(unittest.TestCase):
    def test_change_only_ownership(self):
        counts = score([json.dumps(pair())])["0.31"]
        self.assertEqual(counts["roles_both"], 1)
        self.assertEqual(counts["clear_both"], 1)
        self.assertEqual(counts["other_fields"], 12)
        self.assertEqual(counts["wrong_fields"], 0)

    def test_wrong_citation_loses_pair(self):
        item = pair()
        item["b"]["refs"]["driver"] = 10
        counts = score([json.dumps(item)])["0.31"]
        self.assertEqual(counts["roles"], 1)
        self.assertEqual(counts["roles_both"], 0)
        self.assertEqual(counts["wrong_role_fields"], 1)
        self.assertEqual(counts["other_complete"], 2)

    def test_unrelated_damage_does_not_count_as_reversal(self):
        item = pair()
        item["b"]["text"] = item["b"]["text"].replace(
            "Shaft diameter 14 mm", "Shaft diameter 14 mm or 15 mm"
        )
        counts = score([json.dumps(item)])["0.31"]
        self.assertEqual(counts["roles_both"], 1)
        self.assertEqual(counts["clear_both"], 0)

    def test_nonswap_and_repeats_are_invalid(self):
        item = pair()
        for bad in (item["a"]["line"], item["b"]["line"].replace("shaft=14", "shaft=15")):
            with self.assertRaises(ValueError):
                score([json.dumps(dict(a=item["a"], b=item["b"] | dict(line=bad)))])
        with self.assertRaises(ValueError):
            score([json.dumps(item)] * 2)
