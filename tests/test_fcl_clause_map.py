"""Public fixtures and stub responses. No inference or external data."""

import json
import unittest

from formacad.eval import fcl_clause_map as bench
from formacad.fcl import clause_map, map_review, mesh_review
from formacad.fcl.ground import segment
from tests.test_fcl_conversation import SHAFT, answer, terms
from tests.test_fcl_relation_review import PAIR, REQUEST
from tests.test_fcl_relation_scoring import ROW

SCOPE = "Please model this transmission for our workshop."
EDGE = "Bring Coral into mesh with Blue."
TEXT = PAIR.replace("Transmission.", SCOPE) + EDGE
MAP = [1, ["Coral", "24", 8], ["Blue", "33", 9], 10, [2, 7, 3, 4, 5, 6]]
RAW = json.dumps(MAP)
OUTPUTS = {"14": RAW, "12": json.dumps([1, MAP[2], MAP[1], *MAP[3:]]), "27": "[]"}
RECORD = {"row": ROW | {"text": TEXT, "relation": 10}, "outputs": OUTPUTS}


def confirmation(v):
    return dict(
        meaning="mesh_only",
        sentence=10,
        participants=["Blue", "Coral"],
        confirm_map=v["question"]["map_revision"],
    )


class EvidenceMap(unittest.TestCase):
    def test_request_has_only_numbered_text(self):
        p = clause_map.payload(TEXT)
        self.assertEqual(
            p["messages"][1]["content"], "\n".join(f"[{s.index}] {s.quote}" for s in segment(TEXT))
        )
        self.assertEqual(p["temperature"], 0)
        self.assertNotIn(ROW["line"], json.dumps(p))

    def test_map_shape_coverage_and_types(self):
        self.assertEqual(clause_map.parse(RAW, 10), clause_map.parse(OUTPUTS["12"], 10))
        for obj in (
            [],
            [True, *MAP[1:]],
            [1, ["Blue", "33", True], *MAP[2:]],
            MAP[:-1] + [[2, 7, 0, 0, 5, 6]],
            [10, *MAP[1:]],
            MAP[:-1] + [[2, 7, 3, 4, 5, 9]],
            MAP[:-1] + [[2, 7, 3, 4, 5, 6.0]],
        ):
            with self.assertRaises((ValueError, TypeError)):
                clause_map.parse(json.dumps(obj), 10)
        with self.assertRaises(ValueError):
            clause_map.parse(RAW, 11)

    def test_only_checked_consensus_can_open_a_map(self):
        old = mesh_review.review(TEXT, two_gears=True)
        self.assertIsNone(old["question"])
        for bad in (
            RAW.replace("24", "25"),
            RAW.replace("Coral", "Cor"),
            RAW.replace("2, 7", "7, 2"),
            "null",
            "{}",
            "[" * 1000,
            "text",
            "",
            None,
        ):
            result = map_review.review(TEXT, {"14": RAW, "12": bad}, two_gears=True)
            self.assertEqual(result, old)
        self.assertEqual(map_review.review(TEXT, OUTPUTS), mesh_review.review(TEXT))
        self.assertEqual(
            map_review.review(REQUEST, OUTPUTS, two_gears=True),
            mesh_review.review(REQUEST, two_gears=True),
        )
        self.assertEqual(map_review.review(TEXT, two_gears=True), old)
        self.assertNotIn("token", map_review.review(TEXT, OUTPUTS, two_gears=True)["question"])

    def test_no_model_arithmetic_or_automatic_driver(self):
        session = map_review.Session(two_gears=True)
        v = session.start(TEXT, OUTPUTS)
        self.assertNotIn("driver", terms(v))
        q = v["question"]
        self.assertEqual(q["map"]["sources"], ["12", "14"])
        self.assertEqual(q["map_support"], [1, 8, 9, 10])
        self.assertEqual(q["map"]["scope"]["quote"], SCOPE[:-1])
        q["map"]["sources"].clear()
        w = session.reply(answer(v, confirmation(v)))
        self.assertNotIn("driver", terms(w))
        self.assertEqual(terms(v), terms(w))
        self.assertEqual(w["mesh_confirmation"]["map"]["sources"], ["12", "14"])
        w["mesh_confirmation"]["map"]["dimensions"].clear()
        final = session.reply(answer(w, "Blue"))
        self.assertEqual(terms(final)["driver"], "33")
        self.assertEqual(terms(final)["face"], "shaft")
        self.assertEqual(terms(final)["key"], "module*2")
        self.assertEqual(final["mesh_confirmation"]["map"]["dimensions"]["face"], 7)
        self.assertFalse(final["approved"])
        self.assertEqual(session.stage(2)["intermediate"], "Blue")
        session.start(TEXT, {"12": "[]"})
        with self.assertRaises(ValueError):
            session.stage(2)

    def test_grounding_bound_to_one_review(self):
        s = map_review.Session(two_gears=True)
        t = map_review.Session(two_gears=True, local=True)
        a, b = s.start(TEXT, OUTPUTS), t.start(TEXT)
        self.assertNotEqual(confirmation(a), confirmation(b))
        with self.assertRaises(ValueError):
            s.reply(answer(a, confirmation(b)))
        with self.assertRaises(ValueError):
            s.reply(answer(a, confirmation(a)))
        a = s.start(TEXT, OUTPUTS)
        rev = s.reply(answer(a, confirmation(a)))["revision"]
        self.assertNotEqual(rev, t.reply(answer(b, confirmation(b)))["revision"])
        declined = s.reply(answer(s.start(TEXT, OUTPUTS), "revise"))
        self.assertIsNone(declined["question"])
        self.assertTrue(declined["warnings"])

    def test_unsafe_inventory_and_mesh(self):
        for clause in (
            "Blue and Coral each mesh with two other gears.",
            "Blue and Coral must stay in contact.",
            "Blue drives Coral.",
            "Both mesh with another wheel.",
            "Blue and Coral mesh with a pair of gears.",
            "Blue and Coral must not mesh.",
            "Blue and Coral mesh with eight keys.",
            "Blue meshes with Coral and another gear.",
            "They mesh at 2 mm.",
            "Mesh Coral with Blue only under load.",
        ):
            with self.subTest(clause):
                self.assertIsNone(
                    map_review.review(TEXT.replace(EDGE, clause), OUTPUTS, two_gears=True)[
                        "question"
                    ]
                )
        for heading in (
            "Transmission with one stage and one stage",
            "Transmission with one gear",
            "Transmission with two spur gear stages",
            "Transmission with two gears and a wheel",
        ):
            self.assertIsNone(
                map_review.review(TEXT.replace(SCOPE, heading + "."), OUTPUTS, two_gears=True)[
                    "question"
                ]
            )
        for declaration in (
            "Blue has - 33 teeth",
            "Cut 33 teeth from Blue",
            "Blue has 33 teeth, fit a gear",
            "Blue has 133 teeth",
        ):
            self.assertIsNone(
                map_review.review(
                    TEXT.replace("Gear Blue has 33 teeth", declaration), OUTPUTS, two_gears=True
                )["question"]
            )
        for label in ("Extra", "Optional", "Third", "Motor", "Idler"):
            bad = TEXT.replace("Gear Blue", label + " gear").replace(
                EDGE, "Both should be meshing directly."
            )
            self.assertIsNone(
                map_review.review(
                    bad, {k: v.replace("Blue", label) for k, v in OUTPUTS.items()}, two_gears=True
                )["question"]
            )

    def test_protect_every_measurement_and_unparsed_clause(self):
        for text in (
            TEXT + " Add a cover.",
            TEXT.replace(SHAFT, "Blue shaft diameter 14 mm"),
            TEXT.replace(SHAFT, "Shaft diameter 14 mm with bearing"),
            TEXT.replace(SHAFT, "Shaft diameter 14 in"),
            TEXT.replace(SHAFT, "Shaft diameter 99 mm"),
        ):
            with self.subTest(text):
                v = map_review.review(text, OUTPUTS, two_gears=True)
                self.assertEqual(v, mesh_review.review(text, two_gears=True))
                self.assertNotIn("map", v["question"] or {})

    def test_exact_alternatives_and_raw_map_score(self):
        missing = ROW["refs"] | {"shaft": 0}
        refs = {k: i - (i > 3) for k, i in missing.items()}
        raw = json.dumps([1, ["Coral", "24", 7], ["Blue", "33", 8], 9, [2, 6, 0, 3, 4, 5]])
        cases = [
            RECORD,
            RECORD
            | {
                "row": RECORD["row"]
                | {"text": TEXT.replace("Total clearance", "Fit gap"), "ambiguous": True}
            },
            dict(
                row=ROW | dict(text=TEXT.replace(SHAFT + ". ", ""), refs=refs, relation=9),
                outputs=dict.fromkeys(OUTPUTS, raw),
            ),
            dict(row=dict(text=TEXT + " Add an idler.", group="inventory"), outputs=OUTPUTS),
        ]
        scores = bench.score(map(json.dumps, cases))
        for key in ("local", "14", "12", "consensus"):
            v = scores[key]
            self.assertEqual((v["complete"], v["held"], v["exact"], v["questions"]), (3, 1, 8, 22))
            self.assertEqual(v["wrong_fields"] + v["changed"] + v["premature"], 0)
        self.assertEqual(scores["consensus"]["exact_map"], 3)
        self.assertEqual(scores["27"]["complete"], 1)
        self.assertEqual(scores["0.35"]["complete"], 0)
        with self.assertRaises(ValueError):
            bench.score(map(json.dumps, cases * 2))
