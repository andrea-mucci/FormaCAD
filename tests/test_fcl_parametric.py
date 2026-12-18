import json
import unittest
from fractions import Fraction
from unittest.mock import patch

from formacad.eval.fcl_parametric import score
from formacad.fcl.equations import read_equation, review
from formacad.fcl.parametric import (
    compile_requirements,
    contrast,
    describe,
    dimension_change,
    dispatch,
    driver_range,
    probe,
    trace,
)
from formacad.fcl.spec import Design

LINE = "plate length=180 width=length/2 thickness=18 pocket diameter=width-25 depth=thickness/2"
PLATE = Design.parse(LINE)
TEXT = (
    "Rectangular plate. Length = 180 mm. Width = length / 2. "
    "Pocket diameter = width − 25 mm. Thickness = 18 mm. Depth = thickness / 2."
)


def fields(text):
    r = review(text)
    assert r["approved"] is False and r["status"] == "review only"
    assert not {"line", "key", "geometry"}.intersection(r)
    return {f["field"]: f for f in r["fields"]}


class Parametric(unittest.TestCase):
    def test_roundtrip(self):
        spec = describe(PLATE)
        spec["links"].reverse()
        self.assertEqual(compile_requirements(spec), PLATE)
        self.assertEqual(
            trace(PLATE)["diameter"],
            dict(
                driver="length", path=["diameter", "width", "length"], scale="1/2", offset_mm="-25"
            ),
        )
        self.assertEqual(dispatch({"line": LINE})["revision"], PLATE.rev)
        self.assertEqual(driver_range(PLATE, "length")["minimum"], "50.2")
        self.assertEqual(
            dispatch({"driver": "length", "line": LINE})["bounds"]["affected"],
            ["width", "diameter"],
        )

    def test_invalid_specs(self):
        for key, value in [
            ("mm", "2"),
            ("source", "width"),
            ("source", "missing"),
            ("operation", "multiply"),
            ("target", "length"),
            ("source", "diameter"),
            ("source", "flutes"),
            ("mm", None),
            ("python", "1"),
        ]:
            spec = describe(PLATE)
            spec["links"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                compile_requirements(spec)
        for key, value in [("unit", "cm"), ("value", True), ("value", "width"), ("value", "1e-5")]:
            spec = describe(PLATE)
            spec["inputs"]["length"][key] = value
            with self.assertRaises(ValueError):
                compile_requirements(spec)
        spec = describe(PLATE)
        spec["links"].pop()
        with self.assertRaises(ValueError):
            compile_requirements(spec)

    def test_exact_effects(self):
        after, delta = dimension_change(PLATE, PLATE.rev, "length", "196.125")
        self.assertEqual(after.resolve()["diameter"], Fraction("73.0625"))
        self.assertEqual(delta["changed"]["diameter"]["delta_mm"], "129/16")
        self.assertEqual(delta["unchanged"], ["thickness", "depth"])
        self.assertNotIn("floor", delta["derived"])
        self.assertNotIn("edge_y", delta["derived"])
        self.assertEqual(trace(after), trace(PLATE))
        self.assertEqual(dimension_change(after, after.rev, "length", "180")[0], PLATE)
        for revision, k, n in [
            (after.rev, "length", "190"),
            (PLATE.rev, "width", "81"),
            (PLATE.rev, "length", "180.0"),
            (PLATE.rev, "length", "50.199999"),
        ]:
            with self.assertRaises(ValueError):
                dimension_change(PLATE, revision, k, n)

    def test_structural_and_numeric_contrasts(self):
        frozen = LINE.replace("width-25", "65")
        for proposal in (frozen, LINE.replace("width-25", "length-115")):
            with patch("formacad.fcl.parametric.kernel.validate") as cad:
                r = probe(describe(PLATE), PLATE.rev, "length", "189", proposal=proposal)
                cad.assert_not_called()
            self.assertEqual(r["status"], "hold")
            self.assertEqual(r["comparison"], dict(nominal=True, graph=False, edited="different"))
        self.assertEqual(contrast(PLATE, frozen, "thickness", "17")["edited"], "equal")
        self.assertFalse(contrast(PLATE, frozen, "thickness", "17")["graph"])

    def test_source_links(self):
        data = fields(TEXT)
        self.assertEqual({k: r["suggestion"] for k, r in data.items()}, dict(PLATE.items))
        self.assertEqual(data["diameter"]["resolved_mm"], "65")
        self.assertEqual(data["diameter"]["sentence"], 4)
        self.assertEqual(
            data["diameter"]["equation"],
            dict(target="diameter", source="width", operation="subtract", mm="25"),
        )
        for q, field, binding in [
            (
                "Subtract 1.2 cm from the plate width to obtain the pocket diameter",
                "diameter",
                "width-12",
            ),
            ("Set the plate length to twice the plate width", "length", "width*2"),
            ("Width = 2 × diameter", "width", "diameter*2"),
            ("Pocket depth = 0.5 * thickness", "depth", "thickness/2"),
            ("Make the width 4 mm wider than the pocket diameter", "width", "diameter+4"),
            ("Match the pocket diameter to the plate thickness", "diameter", "thickness"),
        ]:
            eq = read_equation("plate", q)
            self.assertEqual((eq.target, eq.binding), (field, binding))
        for q in [
            "diameter = width + 2",
            "diameter = width / 3",
            "diameter = width + 2 MM",
            "diameter = radius − 2 mm",
            "width = width",
            "diameter = width + thickness",
            "do not double the width to obtain the pocket diameter",
            "width == length / 2",
        ]:
            with self.subTest(q=q):
                self.assertIsNone(read_equation("plate", q))

    def test_incomplete_and_conflicting(self):
        partial = fields("Plate. Width = length / 2. Diameter = width - 25 mm.")
        self.assertNotIn("resolved_mm", partial["diameter"])
        self.assertEqual(partial["diameter"]["driver_bounds_mm"], ["251/5", "500"])
        for text in [
            TEXT + " Discard the formula.",
            TEXT + " Width = 90 mm.",
            TEXT + " Width = thickness.",
            TEXT.replace("Length = 180 mm", "Length = width * 2"),
            TEXT.replace("180 mm", "40 mm"),
        ]:
            with self.subTest(text=text):
                self.assertNotIn("suggestion", fields(text)["diameter"])

    def test_aggregate(self):
        row = json.dumps(
            dict(
                text=TEXT, line=LINE, refs=dict(length=2, width=3, diameter=4, thickness=5, depth=6)
            )
        )
        result = score([row])["equations"]
        self.assertEqual(
            (result["complete"], result["link_correct"], result["chain_including_input"]), (1, 3, 1)
        )
        for lines in ([], [row, row], [row.replace('"text"', '"text":0,"text"')]):
            with self.assertRaises(ValueError):
                score(lines)

    def test_kernel_probe(self):
        r = probe(describe(PLATE), PLATE.rev, "length", "196")
        self.assertEqual(r["status"], "measured preview")
        self.assertFalse(r["approved"])
        self.assertEqual(set(r["geometry"]["witnesses"]), {"length", "width", "diameter"})
        for view in ["direct", "step"]:
            m = r["geometry"]["measurements"]
            self.assertAlmostEqual(m["diameter_mm"][view]["change"], 8)
            self.assertAlmostEqual(m["remaining_mm"][view]["change"], 0)

    def test_partial_proof_cannot_resolve_a_conflict(self):
        for clause in (
            "Width = length / 2 and width is 85 mm",
            "Width = length / 2, then add 5 mm",
            "Width = length / 2. Width = length / 3",
            "Width = length / 2, always 5 mm larger",
            "Width = length / 2. The term width refers to two dimensions",
            "Width = length * 2",
            "Width = length",
        ):
            with self.subTest(clause=clause):
                data = fields("Plate. Length = 180 mm. " + clause + ". Diameter = width - 25 mm.")
                for k in ("width", "diameter"):
                    self.assertNotIn("suggestion", data[k])
        self.assertNotIn("suggestion", fields("Plate. Width = length * 2.")["width"])

    def test_malformed_edit_references(self):
        row = dict(line=LINE, driver="length", value="191", expected=LINE.replace("180", "191"))
        with patch("formacad.fcl.parametric.kernel.validate") as cad:
            for changes in (
                dict(driver="absent"),
                dict(driver="width"),
                dict(value=True),
                dict(value="180"),
                dict(expected=LINE),
                dict(expected=LINE.replace("width-25", "65")),
                dict(
                    expected="gears module=2 driver=24 driven=30 face=8 bore=8 shaft=6 backlash=0.25"
                ),
            ):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    score([json.dumps(row | changes)], edits=True)
            cad.assert_not_called()

    def test_competing_statements_block_dependents_only(self):
        for competing in (
            "A drawing note calls for a plate width of 77 mm.",
            "The plate width must separately measure 92 mm.",
            "Determine the width from the length minus 22 mm.",
        ):
            for text in (TEXT + " " + competing, competing + " " + TEXT):
                result = fields(text)
                self.assertEqual(result["width"]["state"], "conflict")
                self.assertEqual(result["diameter"]["state"], "conflict")
                self.assertEqual(result["depth"]["suggestion"], "thickness/2")

    def test_multiple_claims_for_each_link(self):
        descriptions = [
            (
                "Plate. Length = 180 mm. Width = length/2. Diameter = width-24 mm. Thickness = 16 mm. Depth = thickness/2.",
                {"width": "plate width", "diameter": "pocket diameter", "depth": "cut depth"},
            ),
            (
                "Keyed spindle. Shaft = 28 mm. Seat = shaft-4 mm. Hub = shaft*2. Face = hub/2. Key = 7 mm. Total clearance = 0.1 mm.",
                {"seat": "bearing journal diameter", "hub": "hub OD", "face": "axial hub width"},
            ),
        ]
        for text, labels in descriptions:
            rows = fields(text)
            for k, label in labels.items():
                self.assertEqual(rows[k]["state"], "equation")
                for order in (0, 1):
                    for amount in ("17 mm", "2.7 cm"):
                        extra = f"A separate detail specifies the {label} as {amount}."
                        trial = fields(" ".join((text, extra) if order else (extra, text)))
                        self.assertEqual(trial[k]["state"], "conflict")
