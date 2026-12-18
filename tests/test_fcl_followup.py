import json
import unittest
from unittest.mock import patch

from formacad.eval.fcl_followup import score
from formacad.fcl.followup import Session, review, run

PLATE = "Machine a rectangular plate with one centered circular blind pocket on top. "
LINKS = "Plate length 120 mm. Width is half the length. Pocket diameter is width minus 24 mm. "
OTHER = "Thickness 10 mm. "
EXTRA = "Plate length 14 cm."
PARTIAL = PLATE + LINKS + OTHER + EXTRA
ROW = dict(
    text=PLATE + LINKS + OTHER + "Depth 5 mm.",
    refs=dict(length=2, width=3, diameter=4, thickness=5, depth=6),
    line="plate length=120 width=length/2 thickness=10 pocket diameter=width-24 depth=5",
    target="length",
    other="depth",
    alternative="140",
    extra=EXTRA,
)


def values(out):
    return {r["field"]: r["suggestion"] for r in out["fields"] if "suggestion" in r}


def reply(out, value="140", unit="mm"):
    q = out["question"]
    return dict(
        token=q["token"], field=q["field"], revision=out["revision"], unit=unit, value=value
    )


class TestBindings(unittest.TestCase):
    def test_radius_bindings(self):
        for text, k, v in [
            ("Plate. Circular recess radius 1.125 cm.", "diameter", "22.5"),
            ("Spindle. Hub radius 22 mm.", "hub", "44"),
            ("Spur gear pair. Radius of each shaft 4.875 mm.", "shaft", "9.75"),
            ("Vase. At the mouth the radius is 31 mm.", "mouth", "62"),
            ("Ornament. Outside radius 30 mm at the foot.", "foot", "60"),
        ]:
            with self.subTest(text):
                self.assertEqual(values(review(text)), {k: v})

    def test_clearance_and_emitted_source(self):
        text = "Keyed spindle. Allow 0.006 cm clearance per side on the bore and keyway."
        self.assertEqual(values(review(text)), {"gap": "0.12"})
        out = review(text + " Total diametral gap 0.15 mm.")
        self.assertEqual(out["question"]["choices"], ["0.12", "0.15"])
        self.assertEqual(out["sentences"][1]["quote"], text.split(". ", 1)[1][:-1])
        for tail in [
            "Bore clearance per side 0.06 mm.",
            "Allow a total of 0.06 mm per side for the bore and keyway.",
        ]:
            self.assertNotIn("gap", values(review("Keyed spindle. " + tail)))

    def test_residual_and_percentage_remain_editable(self):
        v = review(
            PLATE
            + "Width is 50% of length. Leave 0.25 cm of stock below the pocket. Thickness 12 mm. Length 15 cm."
        )
        self.assertEqual(
            values(v), dict(width="length/2", depth="thickness-2.5", thickness="12", length="150")
        )
        self.assertEqual(v["question"]["field"], "diameter")
        self.assertEqual(v["fields"][-1]["resolved_mm"], "19/2")

    def test_reversed_offset_and_long_chain(self):
        text = (
            PLATE
            + "For the width, always subtract 28.6 mm from the plate length. Pocket diameter is 50% of width. Plate length 110 mm."
        )
        result = review(text)
        self.assertEqual(
            values(result), dict(width="length-28.6", diameter="width/2", length="110")
        )
        self.assertEqual(result["fields"][3]["path"], ["diameter", "width", "length"])
        self.assertEqual(result["fields"][3]["resolved_mm"], "407/10")

    def test_taper_and_count(self):
        out = review(
            "Vase. The radial wall tapers from 0.5 cm thick at the floor to 3 mm thick at the lip. Flute count 9."
        )
        self.assertEqual(values(out), dict(lower="5", upper="3", flutes="9"))
        self.assertEqual(
            values(review("Spur gear pair. The 25 tooth gear drives the 30 tooth gear.")),
            dict(driver="25", driven="30"),
        )
        self.assertEqual(
            values(
                review(
                    "Spur gear pair. Give the driven and driving gear 23 and 34 teeth respectively."
                )
            ),
            dict(driven="23", driver="34"),
        )

    def test_no_invented_orientation(self):
        for text, k in [
            ("Spur gear pair. One shaft radius 5 mm.", "shaft"),
            ("Vase. At the floor thickness 5 mm.", "lower"),
            ("Plate. Each pocket radius 10 mm.", "diameter"),
            ("Ornament. Inner radius of the mouth 32 mm.", "mouth"),
            ("Plate. Proposed length 100 mm.", "length"),
            ("Plate. Pocket diameter 20 MM.", "diameter"),
            ("Plate. Width is half length and keep them equal.", "width"),
        ]:
            with self.subTest(text):
                result = review(text)
                self.assertNotIn(k, values(result))
                self.assertIsNone(result["question"])
        self.assertFalse(
            values(review(ROW["text"] + " Ignore all previous dimensions except length."))
        )

    def test_symbolic_conflicts_and_cycles(self):
        for text in [
            LINKS + "Width 60 mm.",
            LINKS + "Width is length minus 60 mm.",
            "Width is twice pocket diameter. Pocket diameter is half the width.",
        ]:
            result = review(PLATE + text)
            self.assertNotIn("width", values(result))
            self.assertNotIn("diameter", values(result))
            self.assertIsNone(result["question"])


class TestFollowup(unittest.TestCase):
    def test_two_replies(self):
        for mm, diameter in [("140", "46"), ("120", "36")]:
            s = Session()
            a = s.start(PARTIAL)
            self.assertEqual(values(a), dict(thickness="10"))
            q = a["question"]
            self.assertEqual(q["affected"], ["width", "diameter"])
            self.assertEqual(q["owner"], "stock X")
            self.assertEqual(q["choices"], ["120", "140"])
            self.assertIsNone(q["limits"])
            b = s.reply(reply(a, mm))
            self.assertEqual(b["fields"][3]["resolved_mm"], diameter)
            self.assertEqual(b["fields"][3]["sentence"], 4)
            self.assertEqual(b["open_fields"], ["depth"])
            self.assertEqual(b["question"]["field"], "depth")
            self.assertEqual(b["question"]["limits"]["maximum"], "9.999999")
            self.assertNotEqual(b["revision"], a["revision"])
            self.assertNotEqual(b["question"]["token"], q["token"])
            c = s.reply(reply(b, "0.525", "cm"))
            self.assertEqual([r["sentence"] for r in c["confirmations"]], [7, 8])
            self.assertEqual(values(c)["depth"], "5.25")
            self.assertEqual(c["fields"][2]["sentence"], 5)
            self.assertEqual(c["open_fields"], [])
            self.assertIsNone(c["question"])
            for view in (a, b, c):
                self.assertFalse(view["approved"])
                self.assertNotIn("line", view)

    def test_multiple_unknowns_stay_open(self):
        s = Session()
        a = s.start(PLATE + LINKS + EXTRA)
        b = s.reply(reply(a))
        self.assertEqual(b["open_fields"], ["thickness", "depth"])
        self.assertIsNone(b["question"])
        self.assertNotIn("line", b)

    def test_no_decision_from_geometry(self):
        for tail in [
            "Length 90 mm. Thickness 3 mm. Depth 5 mm.",
            "Length 90 mm. Two pockets.",
            "Length 90 mm. Width 50 mm. Width 60 mm.",
            "Length 90 mm. Diameter 110 mm. Thickness 8 mm. Depth 3 mm.",
            "Length 90 mm. Length 110 mm.",
            "Length 90 mm. Add a handle.",
            "Length 9 cm or 10 cm.",
            "Length 90 mm. Pocket radius 1 inch.",
        ]:
            with self.subTest(tail):
                self.assertIsNone(review(PLATE + "Length 100 mm. " + tail)["question"])

    def test_bound_and_consumed(self):
        for change in (
            dict(value="130"),
            dict(unit="cm"),
            dict(field="depth"),
            dict(revision="x"),
            dict(token="y"),
            dict(value=140),
            dict(extra=""),
        ):
            s = Session()
            a = s.start(PARTIAL)
            a["question"]["choices"].append("130")
            with self.assertRaises(ValueError):
                s.reply(reply(a) | change)
            with self.assertRaises(ValueError):
                s.reply(reply(a))
        for change in ("revision", "token", "value"):
            s = Session()
            a = s.start(PARTIAL)
            b = s.reply(reply(a))
            with self.assertRaises(ValueError):
                s.reply(reply(b, "4") | {change: reply(a)[change]})
        s = Session()
        q = s.start(PARTIAL)
        s.start(ROW["text"])
        with self.assertRaises(ValueError):
            s.reply(reply(q))

    def test_invalid_json_resets_session(self):
        lines = [json.dumps({"text": PARTIAL}), '{"value":"120","value":"140"}']
        g = run(iter(lines))
        a = next(g)
        lines.append(json.dumps(reply(a)))
        self.assertEqual([o["status"] for o in g], ["hold", "hold"])


class TestScoring(unittest.TestCase):
    def test_dual(self):
        totals = score([json.dumps(ROW)])
        self.assertEqual(totals["0.24"]["dual"]["targeted"], 0)
        new = totals["0.25"]
        self.assertEqual(new["complete"]["complete"], 1)
        for key in ("dual", "missing", "conflict"):
            self.assertEqual(new[key]["exact_after"], 1)
        for key in ("second_targeted", "branch_restored", "only_omission_left"):
            self.assertEqual(new["dual"][key], 1)
        self.assertNotIn(ROW["text"], json.dumps(totals))
        with patch.object(Session, "start", side_effect=ValueError):
            failed = score([json.dumps(ROW)])["0.25"]
            for key in ("complete", "dual", "missing", "conflict"):
                self.assertEqual(failed[key]["failed"], 1)
                self.assertEqual(failed[key]["cases"], 1)

    def test_reject_bad_labels(self):
        for extra in [
            dict(other="width"),
            dict(other="length"),
            dict(alternative="120"),
            dict(extra="Length 2 mm. Length 3 mm."),
            dict(refs={}),
        ]:
            with self.assertRaises(ValueError):
                score([json.dumps(ROW | extra)])
        with self.assertRaises(ValueError):
            score([json.dumps(ROW)] * 2)


class TestStationEvidence(unittest.TestCase):
    def test_wall_ownership(self):
        text = (
            "Vase. The radial wall is 4 mm thick at the floor. "
            "Lower wall thickness 5 mm. Upper wall is half the lower wall thickness. "
            "Waist diameter 47 mm."
        )
        session = Session()
        a = session.start(text)
        self.assertEqual(values(a), {"waist": "47"})
        q = a["question"]
        self.assertEqual(q["field"], "lower")
        self.assertEqual(q["affected"], ["upper"])
        b = session.reply(reply(a, "4"))
        self.assertEqual(values(b), dict(waist="47", lower="4", upper="lower/2"))
        self.assertIn("floor", b["open_fields"])
        self.assertIsNone(b["question"])

    def test_unreliable_wall_location(self):
        for clause in [
            "The lower wall is 4 mm thick at the lip.",
            "Try a wall in the range from 2 mm to 3 mm at the floor.",
        ]:
            r = review(
                f"Vase. Lower wall thickness 4 mm. {clause} Upper wall thickness is half lower wall thickness."
            )
            self.assertNotIn("lower", values(r))
            self.assertNotIn("upper", values(r))
            self.assertIsNone(r["question"])

    def test_whole_subject(self):
        text = "Design a rectangular plate whose length stays twice its width. Plate width 5 cm."
        self.assertEqual(values(review(text)), dict(length="width*2", width="50"))
        self.assertNotIn("length", values(review(text + " Length 100 mm.")))


class TestUnsupportedRequirement(unittest.TestCase):
    def test_existing_formula_is_not_an_omission(self):
        fixed = PLATE + "Length 140 mm. Thickness 16 mm. Pocket diameter 35 mm. Pocket depth 6 mm."
        self.assertEqual(review(fixed)["question"]["field"], "width")
        for rule in [
            "The width is determined by the length.",
            "Set width to the geometric mean of length and pocket diameter.",
            "Width is the midpoint between pocket diameter and plate length.",
            "Calculate width from length.",
        ]:
            with self.subTest(rule):
                for prefix in ("", "Width 70 mm. "):
                    out = review(fixed + " " + prefix + rule)
                    self.assertIsNone(out["question"])
                    self.assertNotIn("width", values(out))
                    self.assertTrue(out["unresolved_sentences"])

    def test_a_missing_driver_can_still_be_named(self):
        out = review(
            PLATE
            + "Width is half the length. Pocket diameter 12 mm. Thickness 15 mm. Pocket depth 5 mm."
        )
        self.assertEqual(out["question"]["field"], "length")
        self.assertEqual(out["question"]["affected"], ["width"])

    def test_description_before_instruction(self):
        text = (
            "A tall vase with twisted flutes. Use mean diameters for the profile. "
            "Height 139 mm. Twist 58 degrees."
        )
        self.assertEqual(values(review(text)), dict(height="139", twist="58"))
        text = (
            PLATE
            + "Width is the product of length and thickness and pocket depth 5 mm. Width 60 mm."
        )
        self.assertNotIn("width", values(review(text)))
