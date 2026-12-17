"""Public examples for source inspection, controlled correction and safe failure."""

import json
import unittest
from unittest.mock import patch

from formacad.eval.fcl_requirements import score
from formacad.fcl.planning import Planner, Workbench
from formacad.fcl.requirements import inspect

DRIVE = (
    "Transmission with two keyed spur gears on parallel shafts, two bearings and two split clips per shaft. "
    "Gear module 2 mm. Driver 23 teeth. Driven 33 teeth. Face width 13 mm. "
    "Shaft diameter 14 mm. Square key width 3.5 mm. "
)
VAGUE = "Allow 0.07 mm clearance at both bores and keyways"
OTHER = "Total backlash 0.23 mm"
SPINDLE = (
    "Keyed spindle with one hub and two bearings; journal diameter 25 mm; "
    "hub outside diameter 60 mm; hub axial width 30 mm; square key size 8 mm; "
    "total bore and keyway clearance 0.1 mm"
)


class RequirementTest(unittest.TestCase):
    def test_partial_evidence(self):
        plan = inspect(
            "Spindle with a keyed hub. "
            + VAGUE.replace("both bores and keyways", "the bore and keyway")
        )
        self.assertEqual(len(plan.unresolved), 1)
        self.assertEqual(plan.unresolved[0]["field"], "gap")
        self.assertEqual(plan.fields["key"]["state"], "no source")
        self.assertEqual(plan.fields["hub"]["state"], "mention only")
        self.assertEqual(plan.fields["gap"]["sources"], [2])
        self.assertIn("operation", plan.fields["hub"])
        self.assertEqual(
            inspect(SPINDLE + "; hub axial width 36 mm").fields["face"]["state"],
            "conflicting sources",
        )

    def test_permutation(self):
        for phrase in (
            VAGUE + " and " + OTHER,
            OTHER + " and " + VAGUE,
            OTHER + ". Give the keyways and bores a common clearance of 0.007 cm",
        ):
            text = DRIVE + phrase
            for option, value in (("total", "0.07"), ("per side", "0.14")):
                r = Planner()
                q = r.start(text, {}, {}, "draft")
                self.assertEqual(q["field"], "gap")
                self.assertNotIn("line", q)
                self.assertEqual(q["effects_mm"][option]["gap"], value)
                q["options"].clear()
                out = r.answer(q["key"], option, {}, {}, "draft")
                self.assertFalse(out["approved"])
                for k, v in (("gap", value), ("backlash", "0.23")):
                    evidence = out["evidence"][k]
                    self.assertEqual(evidence["binding"], v)
                    self.assertTrue(text[evidence["absolute"] :].startswith(evidence["literal"]))
                self.assertEqual(out["coverage"]["fit_basis"]["source"], "reply")
                self.assertEqual(r.answer(q["key"], option, {}, {}, "draft")["status"], "hold")

    def test_counts_survive_rewording(self):
        text = DRIVE + OTHER + ". Total bore and keyway clearance 0.1 mm."
        for source, bad in (
            ("Square key width 3.5 mm", "Fit both 3.5 mm square keys on each shaft"),
            ("Square key width 3.5 mm", "Fit both 3.5 mm square keys on each gear"),
            (OTHER, "Each gear has a backlash of 0.23 mm"),
            (OTHER, "0.23 mm backlash each"),
            ("Driver 23 teeth", "23 teeth on each driver gear"),
            (
                "Total bore and keyway clearance 0.1 mm",
                "Give bore and keyway an equal share of 0.1 mm total clearance",
            ),
            (
                "Total bore and keyway clearance 0.1 mm",
                "Bore and keyway share a total clearance of 0.1 mm equally",
            ),
        ):
            with self.subTest(bad=bad):
                self.assertEqual(
                    Planner().start(text.replace(source, bad), {}, {})["status"], "hold"
                )

    def test_missing_is_not_a_free_field(self):
        for text in (
            SPINDLE.replace("two bearings", "two bearings at each journal"),
            SPINDLE.replace("square key size 8 mm", "Fit an 8 mm square key on each side"),
            SPINDLE.replace("journal diameter 25 mm; ", ""),
            SPINDLE + "; Add a fillet",
        ):
            self.assertEqual(Planner().start(text, {}, {})["status"], "hold")

    def test_omission_bounds_and_revision(self):
        for answer, version in (
            ("30 mm", "old"),
            ("29 mm and turn a groove", "new"),
            ("36 mm", "new"),
        ):
            r = Planner()
            q = r.start(SPINDLE, {}, {})
            self.assertEqual(q["field"], "shaft")
            self.assertEqual(q["guidance"]["maximum"], "33")
            self.assertEqual(r.answer(q["key"], answer, {}, {}, version)["status"], "hold")
            self.assertEqual(r.answer(q["key"], "30 mm", {}, {})["status"], "hold")

    @patch("formacad.fcl.session.validate", return_value={"status": "hold"})
    def test_worker_still_has_veto(self, worker):
        session = Workbench()
        q = session.request(json.dumps(dict(request=SPINDLE, revision="one")))
        self.assertEqual(q["field"], "shaft")
        worker.assert_not_called()
        z = session.request(json.dumps(dict(key=q["key"], reply="30 mm", revision="one")))
        self.assertEqual(z["status"], "hold")
        worker.assert_called_once()

    def test_aggregate_scorer(self):
        x = dict(
            text=SPINDLE,
            field="shaft",
            reply="30 mm",
            multiple=SPINDLE.replace("journal diameter 25 mm; ", ""),
            refs=dict(shaft=7, seat=2, hub=3, face=4, key=5, gap=6),
            line="spindle shaft=30 seat=25 hub=60 face=30 key=8 gap=0.1",
        )
        s = score([json.dumps(x)])
        self.assertEqual(s["omissions"]["candidate"]["passed"], 1)
        self.assertNotIn("journal", json.dumps(s))
        with self.assertRaises(ValueError):
            score([json.dumps(x)] * 2)

    def test_wrong_owner_and_conflict(self):
        for bad in (
            VAGUE + " only",
            VAGUE + " per side in total",
            VAGUE + " and add a drain",
            VAGUE.replace("bores", "bearing bores"),
            VAGUE.replace("bores", "shafts"),
        ):
            with self.subTest(bad=bad):
                self.assertEqual(
                    Planner().start(DRIVE + OTHER + ". " + bad, {}, {})["status"], "hold"
                )

    def test_strict_triplet(self):
        text = DRIVE + OTHER + ". Give the bores and keyways a shared clearance of 0.09 mm."
        fit = dict(
            text=text,
            explicit=text.replace("0.09 mm", "0.09 mm per side"),
            adversary=text.replace("two bearings", "three bearings"),
            field="gap",
            reply="per side",
            line="transmission module=2 driver=23 driven=33 face=13 shaft=14 key=3.5 gap=0.18 backlash=0.23",
            refs=dict(module=2, driver=3, driven=4, face=5, shaft=6, key=7, backlash=8, gap=9),
        )
        counters = score([json.dumps(fit)])["fits"]
        self.assertEqual(counters["identified"], 1)
        self.assertEqual(counters["candidate"]["passed"], 1)
        self.assertEqual(counters["candidate"]["blocked"], 18)

    def test_superseded_request(self):
        r = Planner()
        q = r.start(SPINDLE, {}, {}, "old")
        r.start(DRIVE + OTHER + ". " + VAGUE, {}, {}, "new")
        self.assertEqual(r.answer(q["key"], "30 mm", {}, {}, "old")["status"], "hold")

    def test_insufficient_basis(self):
        text = DRIVE + OTHER + ". " + VAGUE
        for bad in (
            text + " only on the driven gear",
            text + " on the shaft end",
            text + ". Use 0.1 mm clearance",
            text.replace("0.07 mm", "0.13 mm"),
        ):
            with self.subTest(bad=bad):
                self.assertEqual(Planner().start(bad, {}, {})["status"], "hold")
