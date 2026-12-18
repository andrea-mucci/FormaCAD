"""Public inputs for the follow-up experiment. No external resources."""

import unittest

from formacad.fcl import metric_review
from formacad.fcl.ground import segment
from tests.test_fcl_targeted import GAP, TEXT, answer, confirmation, rows, terms

FIT = "Allow 0.08 mm clearance between the shaft and the gear bore"
BARE = TEXT.replace(GAP, FIT).replace("Module 2 mm", "Module 2")


class MetricReview(unittest.TestCase):
    def test_explicit_units_and_both_fits(self):
        for basis, gap in (("total", "0.08"), ("per_side", "0.16")):
            s = metric_review.Session(two_gears=True)
            v = s.start(BARE)
            self.assertEqual(v["question"]["field"], "module")
            self.assertIsNone(v["question"]["stated_unit"])
            self.assertEqual(v["question"]["clause"], vars(segment(BARE)[1]))
            self.assertNotIn("module", terms(v))
            w = s.reply(answer(v, "apply"))
            self.assertEqual(w["question"]["field"], "gap")
            self.assertEqual(w["question"]["basis"], "unspecified")
            self.assertEqual(w["question"]["clause"]["quote"], FIT)
            self.assertNotIn("gap", terms(w))
            x = s.reply(answer(w, "both_fits"))
            self.assertEqual(x["sentences"], [vars(p) for p in segment(BARE)])
            self.assertEqual(terms(x)["key"], "module*2")
            self.assertNotIn("backlash", terms(x))
            y = s.reply(answer(x, confirmation(x)))
            z = s.reply(answer(y, "Blue"))
            end = s.reply(answer(z, basis))
            self.assertEqual(terms(end)["gap"], gap)
            self.assertEqual([a["turn"] for a in end["applications"]], [2, 3])
            self.assertEqual(end["mesh_confirmation"]["turn"], 4)
            self.assertEqual(end["component_proof"]["turn"], 5)
            self.assertEqual(rows(end)["gap"]["turn"], 6)
            self.assertFalse(end["approved"] or end["open_fields"])
            self.assertEqual(s.stage(2)["dimensions"]["backlash"], "gap+0.14")
            for k, r in rows(v).items():
                self.assertEqual(rows(end)[k], r)

    def test_both_responses_required(self):
        s = metric_review.Session(two_gears=True)
        a = s.start(BARE)
        b = s.reply(answer(a, "apply"))
        held = s.reply(answer(b, "revise"))
        self.assertFalse(held["question"] or held["approved"])
        self.assertTrue(held["warnings"])
        with self.assertRaises(ValueError):
            s.stage(1)
        with self.assertRaises(ValueError):
            s.reply(answer(b, "both_fits"))
        with self.assertRaises(ValueError):
            s.reply(answer(s.start(BARE), "2"))

    def test_keep_explicit_basis(self):
        raw = "Total diametral clearance between the shaft and gear bore 0.08 mm"
        s = metric_review.Session(two_gears=True)
        v = s.start(BARE.replace(FIT, raw))
        v = s.reply(answer(v, "apply"))
        self.assertEqual(v["question"]["basis"], "total")
        v = s.reply(answer(v, "both_fits"))
        self.assertEqual(rows(v)["gap"]["suggestion"], "0.08")
        self.assertEqual(rows(v)["gap"]["sentence"], 5)

    def test_quantity_screen(self):
        for bad in (
            "Module 2 inches",
            "Shaft module 2",
            "Module -2",
            "Module 2 to 4",
            "Module twice key width",
            "Gear bore and shaft backlash 0.08 mm",
            FIT + " under load",
            FIT + " except on the left",
            FIT + " and 1 mm clearance",
            FIT + " and a bearing",
            FIT + " diametral per side",
            FIT.replace("shaft", "spacer"),
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                metric_review._reading(segment(bad)[0])
