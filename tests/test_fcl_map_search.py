import json
import unittest

from formacad.eval import fcl_map_search as search
from formacad.fcl.ground import segment
from tests.test_fcl_clause_map import TEXT, RECORD, EDGE


class MapSearch(unittest.TestCase):
    def test_find_the_mesh_without_confusing_a_backlash_measurement(self):
        text = TEXT.replace("Backlash equals", "Mesh backlash equals")
        scope, members, mesh = search.locate(segment(text))
        self.assertEqual((scope, mesh), (1, 10))
        self.assertEqual([m.name for m in members], ["Coral", "Blue"])

    def test_multiple_candidates_are_never_tiebroken(self):
        short = TEXT.replace("Face width equals shaft diameter. ", "")
        for text in (
            short + " Transmission.",
            short + " Both gears must mesh.",
            short.replace(EDGE, "Both gears mesh.") + " Gear Pepper has 31 teeth.",
        ):
            with self.assertRaises(ValueError):
                search.locate(segment(text))
        with self.assertRaises(ValueError):
            search.locate(segment(TEXT + " Another stage."))

    def test_a_structure_is_not_a_complete_design(self):
        control = dict(
            text=TEXT.replace("Shaft diameter", "Driver shaft diameter"), group="ownership"
        )
        totals = search.score(map(json.dumps, [RECORD["row"], control]))
        self.assertEqual(
            dict(totals), dict(controls=1, requests=1, correct=1, control_candidates=1)
        )
