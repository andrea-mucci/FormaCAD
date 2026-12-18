import json
import unittest

from formacad.eval.fcl_reference import score
from formacad.fcl import algebra
from formacad.fcl.reference_review import Session, review, run

PLATE = "Rectangular plate with a centered blind circular pocket. "
BASE = PLATE + "Length 110 mm. Width 60 mm and thickness 16 mm. "
CHOICE = "Pocket diameter is half of either width or thickness."
BRANCH = " Depth is one half of pocket diameter."
TEXT = BASE + CHOICE + BRANCH
CASE = dict(
    text=TEXT,
    line="plate length=110 width=60 thickness=16 pocket diameter=width/2 depth=diameter/2",
    refs=dict(length=2, width=3, thickness=3, diameter=4, depth=5),
    target="diameter",
    alternative="thickness/2",
)


def fields(result):
    return {r["field"]: r for r in result["fields"] if "suggestion" in r}


def select(view, source="width"):
    q = view["question"]
    return dict(token=q["token"], field=q["field"], source=source, revision=view["revision"])


class TestAlgebra(unittest.TestCase):
    def test_exact(self):
        for clause, value in [
            ("= 2/4 of width", "width/2"),
            ("= (width * 3) / 6", "width/2"),
            ("= width * 0.5000", "width/2"),
            ("= ½ of width", "width/2"),
            ("is 50 percent less than width", "width/2"),
            ("is 1:2 relative to width", "width/2"),
            ("= thickness divided by ½", "thickness*2"),
            ("= thickness / 50%", "thickness*2"),
            ("= (thickness + 0.5 cm) - 0.75 mm", "thickness+4.25"),
            ("= 0.1 mm + thickness", "thickness+0.1"),
        ]:
            with self.subTest(clause):
                result = review(BASE + "Pocket diameter " + clause + ".")
                self.assertEqual(fields(result)["diameter"]["suggestion"], value)

    def test_operator_scope(self):
        for clause, value in [
            ("Pocket diameter is thickness divided by 1/2", "thickness*2"),
            ("Take 2 mm plus 1 mm off thickness for pocket diameter", "thickness-3"),
            ("Pocket diameter by subtracting 2 mm plus 1 mm from thickness", "thickness-3"),
            ("Pocket diameter = thickness / 1 / 2", "thickness/2"),
        ]:
            with self.subTest(clause):
                self.assertEqual(
                    fields(review(BASE + clause + "."))["diameter"]["suggestion"], value
                )
        for clause in [
            "Pocket diameter = (thickness + 2 mm or depth + 2 mm) * 2",
            "Pocket diameter = 1/100% of thickness",
        ]:
            out = review(BASE + "Depth 4 mm. " + clause + ".")
            self.assertNotIn("diameter", fields(out))
            self.assertIsNone(out["question"])
        out = review(BASE + "Depth 4 mm. Pocket diameter = (thickness or depth) * 2.")
        self.assertEqual(
            {o["binding"] for o in out["question"]["options"]}, {"thickness*2", "depth*2"}
        )

    def test_edits_and_multiple_owners_are_not_nominal(self):
        for clause in [
            "Add 10 mm to the pocket diameter",
            "Each pocket diameter is half of either width or thickness",
            "Give both recesses a diameter of 10 mm",
            "Increase 5 mm on the pocket diameter",
        ]:
            out = review(BASE + "Depth 4 mm. " + clause + ".")
            self.assertNotIn("diameter", fields(out))
            self.assertIsNone(out["question"])
        out = review(BASE + "Add 3 mm to thickness to get the pocket diameter.")
        self.assertEqual(fields(out)["diameter"]["suggestion"], "thickness+3")

    def test_solve_only_for_named_dependent(self):
        for clause, value in [
            ("Solve for width from 2 times width = length", "length/2"),
            ("Solve width + 2 cm = length for width", "length-20"),
            ("Solve length = width * 0.5 for width", "length*2"),
        ]:
            with self.subTest(clause):
                edge = algebra.read("plate", clause)
                self.assertEqual((edge.target, edge.binding), ("width", value))
        for clause in [
            "Solve width*2=length",
            "Solve for depth from width = length",
            "Solve for width from width/0=length",
            "Solve width*3=length for width",
        ]:
            self.assertIsNone(algebra.read("plate", clause))

    def test_missing_operation_is_not_copy(self):
        for clause in [
            "Make pocket diameter a function of thickness",
            "Derive pocket diameter from thickness",
            "Pocket diameter is based on thickness",
        ]:
            out = review(BASE + "Depth 4 mm. " + clause + ".")
            self.assertNotIn("diameter", fields(out))
            self.assertFalse(out["question"])
            self.assertIn(5, out["unresolved_sentences"])

    def test_coordinated_quantities(self):
        out = review(
            PLATE
            + "Length 125 mm, width 70 mm and thickness 12 mm. Pocket diameter = width * 0.5 and depth = thickness / 2."
        )
        self.assertEqual(out["open_fields"], [])
        self.assertEqual(fields(out)["depth"]["resolved_mm"], "6")
        self.assertEqual(fields(out)["diameter"]["sentence"], 3)
        out = review(
            PLATE
            + "Pocket diameter 18 mm. The leader is missing from the diameter callout between two features."
        )
        self.assertNotIn("diameter", fields(out))
        self.assertFalse(out["question"])

    def test_interpolation_is_a_relationship(self):
        for phrase in ("midway between", "halfway between", "interpolated from"):
            out = review(
                BASE + "Depth 4 mm. Pocket diameter should be " + phrase + " thickness and width."
            )
            self.assertNotIn("diameter", fields(out))
            self.assertIsNone(out["question"])
            self.assertTrue(any("request" in w for w in out["warnings"]))
        out = review(BASE + "Depth 4 mm.")
        self.assertEqual(out["question"]["field"], "diameter")

    def test_command_direction(self):
        for clause, expected in [
            ("Use the plate thickness as the pocket diameter", "thickness"),
            ("Use twice the plate thickness for the pocket diameter", "thickness*2"),
        ]:
            rows = fields(review(BASE + clause + "."))
            self.assertEqual(rows["diameter"]["suggestion"], expected)
            self.assertEqual(rows["thickness"]["suggestion"], "16")

    def test_outside_wire(self):
        for rhs in [
            "width / 0",
            "width / 3",
            "width * 0.500001",
            "width * 2 mm",
            "width + 3",
            "2 mm / width",
            "width - 1 mm / 3",
            "width / 2 + 0.01 mm",
            "width - thickness",
            "width + 2 MM",
            "(width * 2",
            "width ** 2",
            "width / 2 unless noted",
        ]:
            with self.subTest(rhs):
                self.assertIsNone(algebra.read("plate", "Pocket diameter = " + rhs))
                out = review(BASE + "Depth 5 mm. Pocket diameter = " + rhs + ".")
                self.assertNotIn("diameter", fields(out))
                self.assertFalse(out["question"])

    def test_mixed_unsupported(self):
        for q in [
            "Depth 5 mm and pocket diameter is the geometric mean of width and length",
            "Pocket diameter 16 mm, but pocket diameter also depends on thickness squared",
            "Depth 5 mm and pocket diameter must be 30% of width",
        ]:
            out = review(BASE + q + ".")
            self.assertNotIn("diameter", fields(out))
            self.assertIsNone(out["question"])
            self.assertTrue(any("request" in w for w in out["warnings"]))

    def test_count_ownership(self):
        out = review("Spur gear pair. The driven gear has 29 teeth and the driver has 23.")
        rows = fields(out)
        self.assertEqual((rows["driver"]["suggestion"], rows["driven"]["suggestion"]), ("23", "29"))


class TestReference(unittest.TestCase):
    def test_both_choices_and_chain(self):
        for source, value in [("width", "15"), ("thickness", "4")]:
            session = Session()
            a = session.start(TEXT)
            self.assertEqual(a["open_fields"], ["diameter", "depth"])
            self.assertEqual(a["question"]["affected"], ["depth"])
            self.assertEqual(a["unresolved_sentences"], [4])
            payload = select(a, source)
            a["question"]["options"].clear()
            b = session.reply(payload)
            self.assertEqual(b["confirmation"]["source"], source)
            self.assertFalse(b["approved"])
            self.assertNotIn("line", b)
            self.assertEqual(b["unresolved_sentences"], [])
            self.assertIsNone(b["question"])
            self.assertNotEqual(b["revision"], a["revision"])
            self.assertEqual(fields(b)["depth"]["resolved_mm"], value)
            self.assertEqual(fields(b)["diameter"]["sentence"], 4)
            self.assertEqual(fields(b)["diameter"]["suggestion"], source + "/2")
            with self.assertRaises(ValueError):
                session.reply(payload)

    def test_implicit_pair_local_only(self):
        prompt = "Pocket diameter is half of that dimension."
        out = review(BASE + prompt + BRANCH)
        self.assertEqual(out["question"]["kind"], "reference")
        for text in [
            BASE + "Depth 5 mm. " + prompt,
            PLATE
            + "Length 130 mm. Thickness 16 mm. Width 60 mm and depth is half thickness. "
            + prompt,
        ]:
            self.assertIsNone(review(text)["question"])

    def test_no_scope_guess(self):
        for clause in [
            "Pocket diameter is either half of width or thickness",
            "Pocket diameter is half of width or twice thickness",
            "Pocket diameter is either width or thickness",
            "Pocket diameter is half of either width or thickness or length",
            "Pocket diameter is half of either width or thickness if possible",
            "Pocket diameter is half of either depth or width",
            "Pocket diameter 20 mm. " + CHOICE,
        ]:
            with self.subTest(clause):
                out = review(BASE + clause.rstrip(".") + "." + BRANCH)
                self.assertIsNone(out["question"])
                self.assertNotIn("diameter", fields(out))
                self.assertNotIn("depth", fields(out))

    def test_equal_values_still_require_choice(self):
        out = review(BASE.replace("16 mm", "60 mm") + CHOICE + BRANCH)
        self.assertEqual(out["question"]["kind"], "reference")

    def test_invalid_is_consumed(self):
        for change in (
            dict(source="length"),
            dict(field="depth"),
            dict(revision="bad"),
            dict(token="bad"),
            dict(source=1),
            dict(value="30"),
        ):
            session = Session()
            payload = select(session.start(TEXT))
            with self.assertRaises(ValueError):
                session.reply(payload | change)
            with self.assertRaises(ValueError):
                session.reply(payload)
        first, second, third = list(
            run([json.dumps(dict(text=TEXT)), '{"field":0,"field":1}', "{}"])
        )
        self.assertTrue(first["question"])
        self.assertEqual(second, third)
        self.assertFalse(second["approved"])

    def test_ordinary_turns(self):
        session = Session()
        a = session.start(BASE + "Pocket diameter 20 mm. Length 120 mm.")
        for k, v in [("length", "120"), ("depth", "6")]:
            self.assertEqual(a["question"]["field"], k)
            a = session.reply(
                dict(
                    token=a["question"]["token"],
                    field=k,
                    value=v,
                    unit="mm",
                    revision=a["revision"],
                )
            )
        self.assertEqual(a["open_fields"], [])

    def test_score_strict(self):
        out = score([json.dumps(CASE)])
        self.assertEqual(out["0.25"]["ambiguous"]["both_exact"], 0)
        self.assertEqual(out["0.26"]["ambiguous"]["both_exact"], 1)
        for row in [
            CASE | dict(alternative="width/2"),
            CASE | dict(alternative="thickness"),
            CASE | dict(alternative="depth/2"),
        ]:
            with self.assertRaises(ValueError):
                score([json.dumps(row)])
        wrong = score([json.dumps(CASE | dict(refs=CASE["refs"] | {"diameter": 3}))])
        self.assertEqual(wrong["0.26"]["ambiguous"]["wrong_question"], 1)
        with self.assertRaises(ValueError):
            score([json.dumps(CASE)] * 2)
