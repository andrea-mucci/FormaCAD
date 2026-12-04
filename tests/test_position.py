import unittest

from cadbench.position import DEMO, KINDS, ROLES, decode, parse
from cadbench.position_data import clauses, trials
from cadbench.position_eval import transfer


class PlacementLanguageTests(unittest.TestCase):
    def test_signed_coordinates_and_explicit_units(self):
        fields = parse(DEMO.replace("-28 mm", "-2.8cm").replace("+12 mm", "+0.5 in"))[1][1]
        self.assertEqual([v for _, v in fields], [9, -28, 12.7])
        self.assertEqual(parse(DEMO.replace("Y +12 mm", "Y 0 mm"))[1][1][-1][1], 0)
        for replacement in (
            "- 28 mm",
            "-.28 mm",
            "28",
            "2e1 mm",
            "28 mm left",
            "28/2 mm",
            "28 mm @0",
            "28,2 mm",
            "-2000 mm",
        ):
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                parse(DEMO.replace("-28 mm", replacement))

    def test_joint_decoder_assigns_each_role_once(self):
        op = [0.0] * len(KINDS)
        op[KINDS.index("hole")] = 10
        rows = [[0.0] * len(ROLES) for _ in range(3)]
        rows[0][ROLES.index("x")] = 5
        rows[0][ROLES.index("y")] = 4
        rows[1][ROLES.index("x")] = 8
        rows[2][ROLES.index("diameter")] = 8
        self.assertEqual(decode(op, rows), ("hole", ("y", "x", "diameter")))

    def test_edit_follows_the_predicted_link_even_if_wrong(self):
        row = next(trials())
        old, value = next(iter(row["request"]["edits"][0].items()))
        names = row["bindings"].copy()
        j = names.index(old)
        k = names.index(old[:-1] + ("x" if old.endswith("y") else "y"))
        names[j], names[k] = names[k], names[j]
        pred = dict(
            request=dict(row["request"], edits=[]), bindings=[dict(parameter=n) for n in names]
        )
        moved = transfer(row, pred)
        self.assertEqual(moved["edits"], [{names[j]: value}])
        self.assertNotEqual(moved["edits"], row["request"]["edits"])
        self.assertEqual(pred["request"]["edits"], [])

    def test_normalized_held_out_clauses(self):
        train = list(clauses())
        texts = {tuple(r["words"]) for r in train}
        self.assertEqual(len(texts), 2640)
        cases = list(trials())
        self.assertEqual(len(cases), 120)
        for row in cases:
            for words, _ in parse(row["prompt"]):
                self.assertNotIn(tuple(words), texts)
