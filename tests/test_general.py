import json
import unittest
from cadbench import general as g, unified as u, cad_request


class GeneralTests(unittest.TestCase):
    def test_angle_types(self):
        c = g.parse(
            "Plate 6 in by 12 cm by 8 mm. Hole about X, angle -17.5°, X 0 mm, Y 9 mm, diameter 4 mm"
        )
        self.assertEqual(g.units(c[1][1]), ["angle", "length", "length", "length"])
        self.assertEqual(c[1][1][0][1], -17.5)
        self.assertEqual(c[0][1][0][1], 152.4)
        for angle in ("46 degrees", "- 20 deg", "90 degrees", "1/2 deg", "20 radians"):
            with self.assertRaises(ValueError):
                g.parse(
                    f"Plate 90 mm 90 mm 8 mm. Tilted hole X 0 mm Y 9 mm diameter 4 mm angle {angle}"
                )

    def test_unit_constraints_override_wrong_logits(self):
        scores = [dict.fromkeys(g.ROLES, 0.0) for _ in range(4)]
        scores[0]["angle"] = 100.0
        tags = {k: dict.fromkeys(v, 0.0) for k, v in g.HEADS.items()}
        ranked = u.ranked([], scores, tags, False, 32, ["length", "angle", "length", "length"])
        self.assertTrue(ranked)
        for _, (t, r) in ranked:
            self.assertTrue(t["kind"].startswith("tilted_"))
            self.assertEqual(r[1], "angle")

    def test_fragment_boundaries(self):
        paths = g.partitions(
            "Width 80 mm. Depth 70 mm. Thickness 10 mm. Mirror left and right. X 15 mm. Y 10 mm. Hole diameter 6 mm."
        )
        self.assertEqual(len(paths), 2)
        self.assertEqual([len(m) for _, m in paths[0]], [3, 3])
        self.assertIn("mirror", paths[0][1][0])
        self.assertIn("mirror", paths[1][0][0])

    def test_questions(self):
        a = dict(kind="tilted_x", mirror="none", x_from="center", y_from="top")
        self.assertIn("tilted_y", g.question(2, (a, ()), (a | dict(kind="tilted_y"), ())))
        self.assertIn("measurement 1", g.question(2, (a, ("x", "y")), (a, ("y", "x"))))

    @unittest.skipUnless(g.WEIGHTS.exists(), "packaged checkpoint required")
    def test_demo_and_legacy_loading(self):
        self.assertTrue(u.load().flexible_plate)
        prompt = (g.OUT / "example/proposal.json").read_text()
        a = cad_request.propose(json.loads(prompt)["prompt"], "general")
        self.assertEqual(
            a["request"], json.loads((g.OUT / "demo/request.json").read_text()) | dict(edits=[])
        )
        self.assertTrue(a["review_required"])

    def test_concentric_roles_share_semantics(self):
        words = ["@", "@"]
        _, boss, _ = g.example(words, ["diameter", "bore"], dict(kind="bored_boss"))
        _, seat, _ = g.example(words, ["mouth", "diameter"], dict(kind="counterbore"))
        self.assertEqual(boss, seat)
        self.assertNotEqual(boss[0], boss[1])

    def test_decoder_restores_local_names(self):
        names = ["x", "y", "mouth", "height", "diameter"]
        scores = [{k: 0.0 if k == name else -100.0 for k in g.ROLES} for name in names]
        tags = {k: dict.fromkeys(v, 0.0) for k, v in g.HEADS.items()}
        tags["kind"]["bored_boss"] = 1.0
        _, (op, roles) = u.ranked([], scores, tags, False, 1, ["length"] * 5, g.ROLE_MAPS)[0]
        self.assertEqual(op["kind"], "bored_boss")
        self.assertEqual(roles, ("x", "y", "diameter", "height", "bore"))

    def test_spatial_normalization_preserves_axis_and_measurements(self):
        for axis in ("horizontal", "vertical"):
            words = f"mirror over the {axis} mid line , x @ , y #".split()
            self.assertEqual(
                g.normalize_spatial(words), f"reflect about {axis} centerline , x @ , y #".split()
            )
        self.assertEqual(
            g.normalize_spatial(["mirror", "both", "axes"]), ["mirror", "both", "axes"]
        )

    def test_plate_question_has_no_placement_heads(self):
        stock = dict(kind="plate")
        self.assertIn(
            "width",
            g.question(
                1,
                (stock, ("width", "depth", "thickness")),
                (stock, ("depth", "width", "thickness")),
            ),
        )
