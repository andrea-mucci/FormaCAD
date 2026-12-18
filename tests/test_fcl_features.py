"""Public toy cases. Never load a study request, response or model checkpoint."""

import json
import unittest
from unittest.mock import patch

from formacad.eval import fcl_features
from formacad.fcl import feature_review, features, frame_math
from formacad.fcl.spec import Design

PLATE = "Rectangular plate with one centered blind round pocket. "
BASE = PLATE + "Length 153 mm. Width 83 mm. Thickness 18 mm. Pocket diameter 18 mm. "


def suggestions(result):
    return {f["field"]: f["suggestion"] for f in result["fields"] if "suggestion" in f}


def triple():
    rows = []
    for source, key in [
        ("thickness", "thickness"),
        ("pocket diameter", "diameter"),
        ("either thickness or pocket diameter", "thickness"),
    ]:
        rows.append(
            dict(
                text=BASE + f"Pocket depth is half of {source}.",
                line=f"plate length=153 width=83 thickness=18 pocket diameter=18 depth={key}/2",
                refs=dict(length=2, width=3, thickness=4, diameter=5, depth=6),
            )
        )
    rows[-1].update(target="depth", alternative="diameter/2")
    return rows


class FeatureTests(unittest.TestCase):
    def test_feature_pass_is_independent(self):
        with patch.object(frame_math, "interpret", side_effect=AssertionError):
            for op in ("is half of", "is four times", "is the cube root of", "matches"):
                row = features.identify("plate", f"Depth {op} the plate thickness.")
                (link,) = row.sentences[0].frames
                self.assertEqual((link.target, link.sources), ("depth", ("thickness",)))
                self.assertEqual(
                    row.describe()[0]["mentions"][0]["candidates"],
                    [dict(field="depth", owner="top pocket", unit="mm")],
                )

    def test_operator_pass_cannot_pick_another_driver(self):
        with patch.object(features, "identify", side_effect=AssertionError):
            for a, b in (("face", "shaft"), ("depth", "diameter"), ("lower", "upper")):
                self.assertEqual(
                    frame_math.interpret(features.Frame(1, a, (b,), False, "@ = @ - 0.3 cm")),
                    (b + "-3",),
                )
            for bad in ("@ = @ * 4", "@ = @ + 2", "@ = 12 mm", "@ = @ / 0", "use @ for @"):
                self.assertFalse(
                    frame_math.interpret(features.Frame(1, "length", ("width",), False, bad))
                )

    def test_label_order_and_units(self):
        result = feature_review.review(
            PLATE
            + "Short side 7.1 cm, long side 150 mm and thickness 12 mm. Pocket diameter 15 mm. Depth is half of thickness."
        )
        self.assertEqual(
            suggestions(result),
            dict(length="150", width="71", thickness="12", diameter="15", depth="thickness/2"),
        )
        self.assertFalse(result["approved"])
        self.assertNotIn("line", result)

    def test_owner_and_axis(self):
        for phrase in ("Shaft OD 8 mm", "Shaft measures 8 mm in diameter", "8 mm diameter shafts"):
            out = feature_review.review("Spur gear pair. " + phrase + ".")
            self.assertEqual(suggestions(out).get("shaft"), "8")
        rows = features.identify(
            "vase", "Lower wall thickness 4 mm and floor thickness 6 mm."
        ).sentences
        self.assertEqual([m.fields for m in rows[0].mentions], [("lower",), ("floor",)])

    def test_ordinal_uses_discourse_order(self):
        for order, field in [
            ("Thickness 18 mm and pocket diameter 18 mm", "diameter"),
            ("Pocket diameter 18 mm and thickness 18 mm", "thickness"),
        ]:
            x = PLATE + order + ". Pocket depth is half the latter."
            out = feature_review.review(x)
            self.assertEqual(suggestions(out).get("depth"), field + "/2")
            self.assertEqual(features.identify("plate", x).sentences[2].mentions[-1].antecedent, 2)

    def test_untyped_pronoun_never_picks_by_value(self):
        text = (
            PLATE
            + "Length 153 mm. Width 83 mm. Thickness 18 mm and pocket diameter 18 mm. Depth is half of that dimension."
        )
        session = feature_review.Session()
        out = session.start(text)
        self.assertNotIn("depth", suggestions(out))
        self.assertEqual(
            {o["source"] for o in out["question"]["options"]}, {"diameter", "thickness"}
        )

    def test_forward_and_reverse(self):
        for clause in [
            "Use half the thickness for the pocket depth",
            "Depth = thickness / 2",
            "Depth is 50% of thickness",
        ]:
            self.assertEqual(
                suggestions(feature_review.review(BASE + clause + "."))["depth"], "thickness/2"
            )

    def test_wrong_owners(self):
        for q in ["Plate diameter 23 mm", "Stock depth 9 mm", "Diameter of the blank 90 mm"]:
            out = feature_review.review(PLATE + q + ".")
            self.assertFalse(suggestions(out))
            self.assertIsNone(out["question"])
        for q in [
            "Driver shaft diameter 9 mm",
            "Shaft diameter of the follower 9 mm",
            "Left-hand bore diameter 9 mm",
        ]:
            self.assertFalse(suggestions(feature_review.review("Spur gear pair. " + q + ".")))

    def test_competing_scope(self):
        for clause in [
            "Depth is half of thickness or pocket diameter",
            "Depth is either thickness or pocket diameter minus 6 mm",
            "Depth is half of either thickness or pocket diameter or plate width",
            "Depth is the mean of thickness and pocket diameter",
            "Depth is half of either thickness or pocket diameter, unless advised otherwise",
        ]:
            with self.subTest(clause):
                result = feature_review.review(BASE + clause + ".")
                self.assertNotIn("depth", suggestions(result))
                self.assertIsNone(result["question"])

    def test_veto_and_unknown_driver(self):
        result = feature_review.review(
            BASE.replace("Width", "Short side") + "I retract the short side and thickness."
        )
        self.assertFalse({"width", "thickness"} & suggestions(result).keys())
        for clause in ("", "Depth 8 mm. "):
            result = feature_review.review(BASE + clause + "Use fixture height for pocket depth.")
            self.assertNotIn("depth", suggestions(result))
            self.assertIsNone(result["question"])

    def test_verified_choice_cannot_be_reused(self):
        s = feature_review.Session()
        result = s.start(triple()[2]["text"])
        self.assertEqual(result["open_fields"], ["depth"])
        q = result["question"]
        answer = dict(
            token=q["token"], revision=result["revision"], field="depth", source="diameter"
        )
        after = s.reply(answer)
        self.assertEqual(suggestions(after)["depth"], "diameter/2")
        self.assertFalse(after["approved"])
        self.assertEqual(after["confirmation"]["turn"], 2)
        with self.assertRaises(ValueError):
            s.reply(answer)

    def test_jsonl_resets(self):
        results = list(feature_review.run([json.dumps(dict(text=triple()[2]["text"])), "{", "{}"]))
        self.assertTrue(results[0]["question"]["token"])
        self.assertEqual(results[1:], [dict(status="hold", approved=False)] * 2)

    def test_matched_benchmark(self):
        group = triple()
        self.assertEqual(
            Design.parse(group[0]["line"]).resolve(), Design.parse(group[1]["line"]).resolve()
        )
        stats = fcl_features.score([json.dumps(dict(triple=group))])
        self.assertEqual(stats["triples"]["0.27"]["equal_diverged"], 1)
        self.assertEqual(stats["triples"]["0.27"]["all_exact"], 1)
        self.assertEqual(stats["explicit"]["stages"]["link_roles"], 2)
        self.assertEqual(stats["ambiguous"]["stages"]["pair_math"], 1)
        self.assertNotIn(group[0]["text"], json.dumps(stats))

    def test_invalid_or_unmatched_labels_abort(self):
        for change in [
            dict(text=triple()[1]["text"].replace("153", "150")),
            dict(line=triple()[0]["line"]),
        ]:
            group = triple()
            group[1].update(change)
            with self.assertRaises(ValueError):
                fcl_features.score([json.dumps(dict(triple=group))])
        with self.assertRaises(ValueError):
            fcl_features.score([json.dumps(triple()[0])] * 2)

    def test_role_names_survive_an_unsupported_operator(self):
        text = BASE + "Depth is four times the pocket diameter."
        (frame,) = features.identify("plate", text).sentences[-1].frames
        self.assertEqual(frame.sources, ("diameter",))
        self.assertFalse(frame_math.interpret(frame))
        review = feature_review.review(text)
        self.assertNotIn("depth", suggestions(review))
        self.assertFalse(review["question"])

    def test_preserve_other_comparisons(self):
        text = PLATE + "Width 82 mm. Allow 30 mm more for the plate length than for its width."
        self.assertEqual(suggestions(feature_review.review(text)).get("length"), "width+30")

    def test_shared_station_heading(self):
        text = "Vase. Outside diameters are 64 mm at the foot, 52 mm at the waist and 99 mm at the shoulder."
        fields = suggestions(feature_review.review(text))
        self.assertEqual(fields, {"foot": "64", "waist": "52", "shoulder": "99"})

    def test_scoped_common_operation(self):
        row = feature_review.review(BASE + "Depth = (thickness or pocket diameter) - 7 mm.")
        self.assertEqual(
            {o["binding"] for o in row["question"]["options"]}, {"diameter-7", "thickness-7"}
        )

    def test_legacy_replies_still_require_a_matching_token(self):
        session = feature_review.Session()
        out = session.start(BASE)
        self.assertEqual(out["question"]["kind"], "missing")
        with self.assertRaises(ValueError):
            session.reply(
                dict(token="bad", revision=out["revision"], field="depth", value="3", unit="mm")
            )
