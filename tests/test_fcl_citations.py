"""Public toy requests only. No model or network dependency."""

import json
import unittest

from formacad.eval import fcl_citations
from formacad.fcl import cited_math, cited_review, locators, span_evidence


def votes(rows):
    return dict.fromkeys(locators.MODELS, json.dumps(rows))


def fields(text, rows):
    out = cited_review.review(text, votes(rows))
    return {f["field"]: f for f in out["fields"] if "suggestion" in f}


TOY = "Plate. Length 145 mm, width 70 mm. Thickness 16 mm. Pocket diameter 25 mm. Depth half the thickness."
ROWS = [
    ["length", 2, "Length 145 mm", "Length", "", ""],
    ["width", 2, "width 70 mm", "width", "", ""],
    ["thickness", 3, "Thickness 16 mm", "Thickness", "", ""],
    ["diameter", 4, "Pocket diameter 25 mm", "Pocket diameter", "", ""],
    ["depth", 5, "Depth half the thickness", "Depth", "thickness", "thickness"],
]


class CitationTest(unittest.TestCase):
    def test_transport_free(self):
        r = locators.payload(TOY)
        self.assertIn("[5] Depth half the thickness", r["messages"][1]["content"])
        self.assertNotIn("145", r["messages"][0]["content"])
        self.assertNotIn("hub", r["grammar"])
        self.assertEqual(r["temperature"], 0)

    def test_exact_unicode_coordinates(self):
        text = "Plate. Ø pocket 30 mm, width 70 mm."
        c = span_evidence.align(text, json.dumps([ROWS[1]]))["width"]
        self.assertEqual(c.target.start, text.index("width"))
        self.assertEqual(c.target.read(text), "width")
        self.assertEqual(c.clause.read(text), "width 70 mm")

    def test_reject_untrusted_citations(self):
        for row in [
            ["length", True, "Length 145 mm", "Length", "", ""],
            ["length", 1, "Length 145 mm", "Length", "", ""],
            ["length", 2, "Length 145.0 mm", "Length", "", ""],
            ["length", 2, "Length 145 mm", "width", "", ""],
            ["length", 2, "Length 145 mm", "Length", "length", "Length"],
            ["length", 2, "Length 145 mm", "Length", "width", ""],
            ["length", 2, "Length 145 mm", "Length", "", "", "145"],
            ["width", 2, "width 70 mm", "wid", "", ""],
            ["width", 2, "width 70 mm", "width", "length", "width"],
            ["wall", 2, "width 70 mm", "width", "", ""],
        ]:
            self.assertFalse(span_evidence.align(TOY, json.dumps([row])))
        self.assertFalse(span_evidence.align(TOY, json.dumps([ROWS[1]] * 2)))
        self.assertFalse(
            span_evidence.align("Plate. Length 145 mm, Length 145 mm.", json.dumps([ROWS[0]]))
        )
        self.assertFalse(
            span_evidence.align(
                "Plate. Width 22.9 mm.", json.dumps([["width", 2, "Width 22", "Width", "", ""]])
            )
        )

    def test_model_votes(self):
        responses = votes([])
        responses["27"] = json.dumps(ROWS)
        self.assertFalse(span_evidence.corroborate(TOY, responses))
        responses["12"] = json.dumps(ROWS[:-1])
        self.assertEqual(set(span_evidence.corroborate(TOY, responses)), {r[0] for r in ROWS[:-1]})
        with self.assertRaises(ValueError):
            span_evidence.corroborate(TOY, {"27": responses["27"]})

    def test_complete_graph(self):
        out = cited_review.review(TOY, votes(ROWS))
        self.assertFalse(out["approved"])
        self.assertNotIn("line", out)
        self.assertFalse(out["open_fields"])
        depth = fields(TOY, ROWS)["depth"]
        self.assertEqual(depth["suggestion"], "thickness/2")
        self.assertEqual(depth["resolved_mm"], "8")
        self.assertEqual(depth["evidence"]["12"]["source"]["quote"], "thickness")

    def test_ownership_swap(self):
        rows = [["length", 2, "width 70 mm", "width", "", ""]]
        group = span_evidence.corroborate(TOY, votes(rows))
        self.assertFalse(cited_math.verify("plate", TOY, group))
        self.assertNotEqual(fields(TOY, rows)["length"]["suggestion"], "70")

    def test_no_operator_erasure(self):
        t = "Plate. Length twice the width minus 5 mm."
        rows = [
            ["length", 2, "Length twice the width minus 5 mm", "Length", "width", "twice the width"]
        ]
        self.assertFalse(cited_math.verify("plate", t, span_evidence.corroborate(t, votes(rows))))
        rows = [["length", 2, "Length twice the width", "Length", "width", "width"]]
        self.assertNotIn("length", fields(t, rows))

    def test_guard_clipped_modifiers(self):
        for suffix in [" per side", " if the blank fits", " or 7 mm", " per pass"]:
            self.assertNotIn(
                "depth",
                fields(
                    "Plate. Depth 9 mm" + suffix + ".",
                    [["depth", 2, "Depth 9 mm", "Depth", "", ""]],
                ),
            )

    def test_exact_units(self):
        t = "Plate. Width 2.25 inches."
        self.assertEqual(
            fields(t, [["width", 2, "Width 2.25 inches", "Width", "", ""]])["width"]["suggestion"],
            "57.15",
        )

    def test_held_inputs(self):
        for request in ["{}", "null", '{"text":"Plate","text":"Plate","outputs":{}}', "[" * 1500]:
            self.assertEqual(
                list(cited_review.run([request])), [dict(status="hold", approved=False)]
            )

    def test_paired_aggregate(self):
        item = dict(
            row=dict(
                text=TOY,
                line="plate length=145 width=70 thickness=16 pocket diameter=25 depth=thickness/2",
                refs={r[0]: r[1] for r in ROWS},
            ),
            outputs=votes(ROWS),
            labels={r[0]: [r[3], r[5]] for r in ROWS},
        )
        result = fcl_citations.score([json.dumps(item)])
        self.assertEqual(result["0.28"]["complete"], 1)
        self.assertEqual(result["evidence"]["link_labels"], 1)
        self.assertEqual(result["evidence"]["literal_math"], 4)
        self.assertNotIn("145", json.dumps(result))
        with self.assertRaises(ValueError):
            fcl_citations.score([json.dumps(item)] * 2)

    def test_overlap_without_unanimity(self):
        # A long phrase cannot tie two disjoint votes into a majority.
        text = "Plate. X span length 130 mm."
        answers = {
            key: json.dumps([["length", 2, "X span length 130 mm", label, "", ""]])
            for key, label in zip(locators.MODELS, ("X", "X span length", "length"), strict=True)
        }
        self.assertFalse(span_evidence.corroborate(text, answers))

    def test_case_recovery_keeps_original_and_never_relaxes_clause(self):
        row = ["length", 2, "Length 145 mm", "length", "", ""]
        c = span_evidence.align(TOY, json.dumps([row]))["length"]
        self.assertEqual(c.target.read(TOY), "Length")
        row[2] = "length 145 mm"
        self.assertFalse(span_evidence.align(TOY, json.dumps([row])))

    def test_citations_do_not_clarify_on_behalf_of_user(self):
        t = "Plate. Thickness 19 mm. Width 44 mm. Diameter equals width or thickness."
        out = fields(t, [["diameter", 4, "Diameter equals width", "Diameter", "width", "width"]])
        self.assertNotIn("diameter", out)

    def test_consistent_local_path(self):
        result = cited_review.review(TOY)
        self.assertEqual(
            fcl_citations._predictions(result),
            fcl_citations._predictions(cited_review.review(TOY, votes([]))),
        )
        self.assertTrue(all(set(f.get("evidence", {})) <= {"rules"} for f in result["fields"]))

    def test_citations_cannot_fill_contradiction_or_its_dependents(self):
        out = fields(TOY + " Thickness 11 mm.", ROWS)
        self.assertFalse(out.keys() & {"depth", "thickness"})

    def test_units_and_operator_are_deterministic(self):
        for clause in ["Width 20 deg", "Width 20", "Width 20 cm per side"]:
            t = "Plate. " + clause + "."
            groups = span_evidence.corroborate(t, votes([["width", 2, clause, "Width", "", ""]]))
            self.assertFalse(cited_math.verify("plate", t, groups))
        for op, expected in [("2 ×", "width*2"), ("0.5 *", "width/2"), ("0.7 *", None)]:
            clause = "Length = " + op + " width"
            t = "Plate. " + clause + "."
            groups = span_evidence.corroborate(
                t, votes([["length", 2, clause, "Length", "width", "width"]])
            )
            result = cited_math.verify("plate", t, groups)
            self.assertEqual(result.get("length", (None,))[0], expected)

    def test_explicit_bounds_are_not_nominal(self):
        for clause in [
            "Thickness limited to 15 mm",
            "Thickness upper bound 15 mm",
            "Thickness ≤ 15 mm",
            "Thickness 15 mm minimum",
            "Thickness under 15 mm",
        ]:
            text = "Plate. " + clause + ". Depth half the thickness."
            rows = [["thickness", 2, clause, "Thickness", "", ""]]
            self.assertFalse(fields(text, rows).keys() & {"thickness", "depth"})
            self.assertFalse(cited_review.review(text)["question"])

    def test_deferred_measurement_is_not_an_order(self):
        text = "Plate. Length 130 mm. Width 53 mm. Thickness 16 mm. Pocket diameter 25 mm. Depth pending measurement."
        self.assertFalse(cited_review.review(text)["question"])
        self.assertNotIn("depth", fields(text, []))

    def test_inequality_vs_relative_offset(self):
        text = "Plate. Length 135 mm. Width 51 mm less than length."
        self.assertEqual(fields(text, [])["width"]["suggestion"], "length-51")

    def test_owner_versus_heading(self):
        self.assertFalse(cited_math.non_nominal("Spindle for a test fixture"))
        self.assertTrue(cited_math.non_nominal("The fixture key width is 9 mm"))
        self.assertTrue(cited_math.non_nominal("Jig bore diameter 22 mm"))

    def test_owner_outside_the_quote(self):
        for subject in ("carrier", "stud carrier", "shaft carrier"):
            text = f"Spindle. The {subject} has a shaft diameter of 31 mm."
            rows = [["shaft", 2, "shaft diameter of 31 mm", "shaft diameter", "", ""]]
            self.assertNotIn("shaft", fields(text, rows))
            self.assertFalse(cited_review.review(text)["question"])
        self.assertFalse(
            cited_math.external_owner("spindle", "The main shaft has a diameter of 31 mm")
        )
        self.assertFalse(cited_math.external_owner("gears", "Each gear has a bore of 12 mm"))
        self.assertTrue(cited_math.external_owner("plate", "The insert's depth is 3 mm"))

    def test_purpose_preserves_qualification(self):
        self.assertFalse(cited_math.non_nominal("A vase for a prototype"))
        self.assertTrue(cited_math.non_nominal("A vase for a prototype with height pending"))
        self.assertTrue(cited_math.non_nominal("Prototype height 145 mm"))

    def test_lazy_channels(self):
        requests = []

        def empty(name):
            requests.append(name)
            return "[]"

        view, channels = cited_review.staged(TOY, empty)
        self.assertFalse(view["approved"])
        self.assertFalse(channels)
        self.assertFalse(requests)
        view, channels = cited_review.staged("Plate. Width 83 mm.", empty)
        self.assertTrue(view["open_fields"])
        self.assertEqual(channels, ("27", "12", "14"))
        self.assertEqual(list(channels), requests)

    def test_pair_exit(self):
        t = TOY.replace("Length", "Longest edge")
        rows = [["length", 2, "Longest edge 145 mm", "Longest edge", "", ""], *ROWS[1:]]
        view, channels = cited_review.staged(t, lambda name: json.dumps(rows))
        self.assertEqual(channels, ("27", "12"))
        self.assertFalse(view["open_fields"])
        self.assertFalse(view["approved"])
