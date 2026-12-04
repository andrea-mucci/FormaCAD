import unittest
from cadbench.seat import DEMO, FIELDS, KINDS, ROLES, WEIGHTS, decode, load, parse
from cadbench.seat_data import trials
from cadbench.machining import compile_graph
from cadbench.design import build, compare_shapes


class SeatTests(unittest.TestCase):
    def test_units_and_markers(self):
        words, mentions = parse(
            DEMO.replace("-28 mm", "-1.25 inches").replace("90 degrees", "90-degree included angle")
        )[2]
        self.assertIn("rightangle", words)
        self.assertEqual(sum(v is None for _, v in mentions), 2)
        self.assertEqual(parse(DEMO.replace("-28 mm", "-1.25 inches"))[1][1][0][1], -31.75)
        for bad in (
            "82 degrees",
            "-90 degrees",
            "90 degrees 90 degrees",
            "90 radians",
            "90 mm angle",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(DEMO.replace("90 degrees", bad))
        for bad in ("- 28 mm", "1/8 in", "28", "28 ft", "1e3 mm", "-1001 mm", "@1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(DEMO.replace("-28 mm", bad))

    def test_decoder_requires_unique_roles(self):
        op = [0] * len(KINDS)
        op[KINDS.index("taper")] = 8
        scores = [[0.0] * len(ROLES) for _ in range(5)]
        for i, row in enumerate(scores):
            row[ROLES.index(FIELDS["taper"][i])] = 5
        scores[1][ROLES.index("x")] = 6
        self.assertEqual(decode(op, scores, False), ("taper", FIELDS["taper"]))
        with self.assertRaises(ValueError):
            decode(op, scores, True)
        with self.assertRaises(ValueError):
            decode(op, scores[:4], False)

    def test_reference_links_and_independent_values(self):
        data = list(trials())
        self.assertEqual(len(data), 96)
        self.assertEqual(sum(r["shared"] for r in data), 48)
        for row in data:
            req = row["request"]
            ref = next(iter(req["edits"][0]))
            self.assertEqual(row["bindings"].count(ref) > 1, row["shared"])
            self.assertEqual(len(row["bindings"]), sum(len(m) for _, m in parse(row["prompt"])))
        shared = data[0]["request"]
        graph = compile_graph(shared)
        self.assertEqual(
            compare_shapes(build(graph)[0], build(graph, shared["edits"][0])[0])["status"], "fail"
        )

    @unittest.skipUnless(WEIGHTS.exists(), "release checkpoint needed")
    def test_demo_and_unresolved_reference(self):
        model = load()
        pred = model.inspect(DEMO)
        a, b = pred["request"]["holes"]
        self.assertEqual(a["kind"], "counterbore")
        self.assertEqual(b["kind"], "countersink")
        self.assertEqual(a["mouth"], b["mouth"])
        self.assertEqual(a["diameter"], b["diameter"])
        self.assertNotIn("recess", b)
        self.assertEqual(sum(x["shared"] for x in pred["bindings"]), 2)
        with self.assertRaises(ValueError):
            model.inspect(DEMO.replace("bore diameter 6 mm", "same bore as previous"))
        with self.assertRaises(ValueError):
            model.inspect(DEMO.replace("Countersink", "Counterbore"))
