"""Public toy inputs only. No weights, benchmark prompts or CAD execution."""

import json
import unittest
from unittest.mock import patch

from formacad.eval.fcl_dimensions import score
from formacad.fcl.dimension_review import Session, run
from formacad.fcl.dimensions import review

HEADER = "Machine a rectangular plate with one centered circular blind pocket on top. "
CHAIN = "Width = length / 2. Pocket diameter = width - 18 mm. Stock thickness 1.8 cm and pocket depth 5 mm."
MISSING = HEADER + CHAIN
COMPLETE = HEADER + "Plate length 16 cm. " + CHAIN
CONFLICT = COMPLETE + " Length 200 mm."


def fields(result):
    return {r["field"]: r["suggestion"] for r in result["fields"] if "suggestion" in r}


def reply(r, value="16"):
    q = r["question"]
    return dict(token=q["token"], field=q["field"], value=value, unit="cm", revision=r["revision"])


class TestReview(unittest.TestCase):
    def test_exact_claims(self):
        for text in [COMPLETE, COMPLETE + " Length 160.000 mm."]:
            r = review(text)
            self.assertFalse(r["approved"])
            self.assertNotIn("line", r)
            self.assertIsNone(r["question"])
            self.assertEqual(
                fields(r),
                dict(
                    length="160", width="length/2", diameter="width-18", thickness="18", depth="5"
                ),
            )

    def test_qualified_length_blocks_only_its_branch(self):
        r = review(COMPLETE + " The plate length is provisional.")
        self.assertEqual(fields(r), dict(thickness="18", depth="5"))
        self.assertIsNone(r["question"])
        self.assertTrue(r["warnings"])

    def test_local_geometric_conflict(self):
        r = review(COMPLETE.replace("depth 5", "depth 23"))
        self.assertEqual(fields(r), dict(length="160", width="length/2", diameter="width-18"))
        self.assertIsNone(r["question"])

    def test_block_ambiguous_values(self):
        for q in [
            "Depth 3 to 5 mm",
            "Depth 3–5 mm",
            "Depth max 5 mm",
            "Depth 3 mm max",
            "Depth 3 mm, plus 2 mm",
            "Depth 5 MM",
            "Depth 8 mm or 2 mm",
            "Depth -2 mm",
            "Pocket depth 8 mm. Pocket depth 11 mm",
        ]:
            with self.subTest(q):
                r = review(
                    HEADER + "Plate 10 cm long, 6 cm wide, 8 mm thick. Pocket diameter 20 mm. " + q
                )
                self.assertNotIn("depth", fields(r))
                self.assertIsNone(r["question"])

    def test_wrong_owner(self):
        for q in ["Plate diameter 10 mm.", "Use a 3 mm diameter cutter.", "A 5 mm diameter drill."]:
            r = review(HEADER + "Plate 10 cm long, 6 cm wide, 8 mm thick. " + q)
            self.assertNotIn("diameter", fields(r))
            self.assertIsNone(r["question"])

    def test_conflict_blocks_every_dependent(self):
        for text in (CONFLICT, HEADER + "Length 20 cm. Plate length 160 mm. " + CHAIN):
            s = Session()
            r = s.start(text)
            self.assertEqual(fields(r), dict(thickness="18", depth="5"))
            q = r["question"]
            self.assertEqual(q["kind"], "conflict")
            self.assertEqual(q["choices"], ["160", "200"])
            self.assertEqual(set(q["affected"]), {"width", "diameter"})
            a = s.reply(reply(r, "20"))
            self.assertEqual(fields(a)["length"], "200")
            self.assertEqual(fields(a)["diameter"], "width-18")
            self.assertEqual(
                next(row for row in a["fields"] if row["field"] == "diameter")["resolved_mm"], "82"
            )
            self.assertEqual(a["confirmation"]["supersedes"], q["claims"])
            self.assertFalse(a["approved"])
            self.assertNotIn("line", a)
            with self.assertRaises(ValueError):
                s.reply(reply(r))

    def test_no_guessing(self):
        for tail in [
            " Length 200 mm. Length 210 mm.",
            " Width 80 mm.",
            " Pocket depth 8 mm. Plate length 220 mm.",
        ]:
            self.assertIsNone(review(COMPLETE + tail)["question"])
        for text in [MISSING + " Add a handle.", HEADER + "Width 8 cm."]:
            self.assertIsNone(review(text)["question"])

    def test_missing_and_reply_bounds(self):
        s = Session()
        r = s.start(MISSING)
        self.assertEqual(r["question"]["kind"], "missing")
        self.assertEqual(r["question"]["limits"]["minimum"], "36.2")
        self.assertEqual(fields(s.reply(reply(r))), fields(review(COMPLETE)))
        with self.assertRaises(ValueError):
            s.reply(reply(s.start(MISSING), "3.61"))

    def test_stale_cross_session_and_invalid_responses(self):
        for update in (
            dict(value="18"),
            dict(value=16),
            dict(token=""),
            dict(field="depth"),
            dict(revision="wrong"),
            dict(unit="m"),
            dict(other=1),
        ):
            s = Session()
            r = s.start(CONFLICT)
            r["question"]["choices"].append("180")
            with self.assertRaises(ValueError):
                s.handle(reply(r) | update)
            with self.assertRaises(ValueError):
                s.reply(reply(r))
        s = Session()
        for bad in ([], reply(Session().start(CONFLICT)), reply(s.start(MISSING))):
            r = s.start(CONFLICT)
            with self.assertRaises(ValueError):
                s.handle(bad)
            with self.assertRaises(ValueError):
                s.reply(reply(r))

    def test_invalid_json_resets_session(self):
        gen = run(iter([json.dumps(dict(text=MISSING)), '{"field":1,"field":2}']))
        self.assertEqual(next(gen)["question"]["field"], "length")
        self.assertEqual(next(gen), dict(status="hold", approved=False))


class TestScoring(unittest.TestCase):
    def test_local_pair(self):
        sample = dict(
            text=COMPLETE,
            missing=MISSING,
            target="length",
            line="plate length=160 width=length/2 thickness=18 pocket diameter=width-18 depth=5",
            refs=dict(length=2, width=3, thickness=5, diameter=4, depth=5),
        )
        for kind in ("missing", "conflict"):
            row = sample.copy()
            if kind == "conflict":
                del row["missing"]
                row["conflict"] = CONFLICT
            r = score([json.dumps(row)])["dimensions"]
            self.assertEqual(r[kind]["targeted"], 1)
            self.assertEqual(r[kind]["exact_after"], 1)
            self.assertEqual(r[kind]["unrelated_correct"], 2)
            self.assertEqual(r["complete"]["complete"], 1)
        with patch.object(Session, "start", side_effect=ValueError):
            r = score([json.dumps(sample)])["dimensions"]
            self.assertEqual(r["complete"]["failed"], 1)
            self.assertEqual(r["missing"]["failed"], 1)
        for obj in [
            sample | dict(missing=COMPLETE),
            sample | dict(target="width"),
            sample | dict(refs={}),
        ]:
            with self.assertRaises(ValueError):
                score([json.dumps(obj)])

    def test_disputed_controls(self):
        r = json.dumps(dict(text=CONFLICT, family="plate", target="length"))
        self.assertEqual(score([r])["dimensions"]["controls"]["target_suggested"], 0)
        with self.assertRaises(ValueError):
            score([r, r])


class TestContext(unittest.TestCase):
    def test_partial_and_retracted(self):
        for suffix in (
            "Depth 4 mm and 7 mm.",
            "Depth 1,5 mm.",
            "Depth 2 or 3 mm.",
            "Depth 8 mm. The previous number might be the remaining stock.",
            "Depth 4 mm. Depth 2 x 3 mm.",
        ):
            with self.subTest(suffix):
                r = review(
                    HEADER
                    + "Plate length 100 mm. "
                    + CHAIN.split(" and pocket depth")[0]
                    + ". "
                    + suffix
                )
                self.assertNotIn("depth", fields(r))
                self.assertIsNone(r["question"])

    def test_diameter_per_part(self):
        text = "Two spur gears. Each shaft has a diameter of 8 mm. Face width = shaft diameter. Shaft diameter 9 mm. Module 1.25 mm."
        r = review(text)
        self.assertEqual(fields(r), {"module": "1.25"})

    def test_derived_constraint(self):
        r = review(
            "Spur gears. Driver 23 teeth. Driven 33 teeth. Module 2 mm. Hold the axes 58 mm apart. Gear face width 14 mm."
        )
        self.assertEqual(fields(r), {"face": "14"})
        self.assertIsNone(r["question"])

    def test_taper(self):
        text = (
            "Vase. Taper the wall from 0.4 cm at the base to 3 mm at the rim. Floor thickness 8 mm."
        )
        self.assertEqual(fields(review(text)), dict(lower="4", upper="3", floor="8"))

    def test_two_clearances(self):
        r = review(
            "Keyed spindle. Total gap 0.1 mm at bore and 0.14 mm total across the keyway. Shaft diameter 32 mm."
        )
        self.assertEqual(fields(r), dict(shaft="32"))
