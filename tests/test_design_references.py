"""Structural checks for the blind fixture, independent of any predictor or review."""

from collections import Counter
import re
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program, required
from formacad.eval.design_references import omitted_fields, records, swaps


def _numbers(row):
    return [float(s) for s in re.findall(r"\d+(?:\.\d+)?", row["text"])]


class DesignReferencesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = records()
        cls.complete = cls.rows[::2]
        cls.edited = cls.rows[1::2]

    def test_inventory(self):
        self.assertEqual(self.rows, records())
        self.assertEqual(len(self.rows), 384)
        self.assertEqual(len({r["text"] for r in self.rows}), 384)
        self.assertEqual(
            Counter(r["family"] for r in self.complete),
            {"shaft": 96, "planter": 48, "plate": 24, "ring": 24},
        )
        self.assertEqual({r["target"].ops for r in self.complete}, set(ASSEMBLY_PROGRAMS))
        self.assertEqual(
            Counter(r["issue"] for r in self.edited),
            {"omission": 64, "unsupported": 64, "conflict": 64},
        )
        for ops in ASSEMBLY_PROGRAMS:
            issues = Counter(
                edit["issue"]
                for good, edit in zip(self.complete, self.edited)
                if good["target"].ops == ops
            )
            self.assertEqual(len(issues), 3)
            self.assertEqual(len(set(issues.values())), 1)

    def test_pairs_and_schema(self):
        keys = {"pair", "family", "cluster", "issue", "target", "text", "missing"}
        for pair, (good, edit) in enumerate(zip(self.complete, self.edited)):
            with self.subTest(pair=pair):
                for row in (good, edit):
                    self.assertEqual(set(row), keys)
                    self.assertEqual(row["pair"], pair)
                    self.assertEqual(row["family"], good["target"].ops[0])
                    self.assertEqual(row["cluster"], good["cluster"])
                    # Count punctuation and decimal components separately.
                    tokens = re.findall(r"\d{1,3}|[^\W\d_]+|[^\w\s]", row["text"])
                    self.assertLessEqual(len(tokens), 145)
                    self.assertIn("mm", row["text"])
                self.assertEqual(good["issue"], "complete")
                self.assertIsNone(good["missing"])
                target = good["target"]
                self.assertIsInstance(target, Program)
                self.assertEqual(target, Program.from_dict(target.to_dict()))
                self.assertEqual(tuple(target.values), required(target.ops))
                self.assertIsNone(edit["target"])
                if edit["issue"] != "omission":
                    self.assertIsNone(edit["missing"])

    def test_operand_sources_and_signs(self):
        signs = set()
        for row in self.complete:
            with self.subTest(pair=row["pair"]):
                v = row["target"].values
                self.assertCountEqual(_numbers(row), [abs(x) for x in v.values()])
                self.assertEqual(len(set(_numbers(row))), len(v))
                self.assertTrue(all(x > 0 for key, x in v.items() if key != "twist"))
                if "twist" in v:
                    signs.add(v["twist"] > 0)
                    direction = "counterclockwise" if v["twist"] > 0 else "clockwise"
                    self.assertRegex(row["text"], rf"\b{direction}\b")
                    self.assertNotRegex(row["text"], r"[-+]\d")
        self.assertEqual(signs, {True, False})

    def test_counterfactuals(self):
        self.assertEqual(swaps(), [(n, n + 1) for n in range(0, 144, 2)])
        for first, second in swaps():
            with self.subTest(pair=first):
                a, b = self.complete[first], self.complete[second]
                self.assertEqual(a["cluster"], b["cluster"])
                self.assertEqual(a["target"].ops, b["target"].ops)
                self.assertEqual(_numbers(a), _numbers(b))
                self.assertCountEqual(
                    re.findall(r"\w+", a["text"].lower()), re.findall(r"\w+", b["text"].lower())
                )
                other = {"shaft": "shell", "planter": "floor"}[a["family"]]
                expected = dict(a["target"].values)
                expected["wall"], expected[other] = expected[other], expected["wall"]
                self.assertNotEqual(a["target"], b["target"])
                self.assertEqual(expected, b["target"].values)

    def test_clusters(self):
        self.assertEqual(
            Counter(r["cluster"] for r in self.complete),
            {i: 2 if i < 72 else 1 for i in range(120)},
        )
        by_suffix = {}
        for row in self.complete:
            key = "length" if row["family"] == "plate" else "diameter"
            suffix = f"{row['target'].values[key]:.3f}".split(".")[1]
            self.assertNotEqual(suffix[-1], "0")
            self.assertEqual(by_suffix.setdefault(suffix, row["cluster"]), row["cluster"])
        self.assertEqual(len(by_suffix), 120)

    def test_omissions(self):
        expected = {}
        ambiguous = []
        for good, edit in zip(self.complete, self.edited):
            if edit["issue"] != "omission":
                continue
            with self.subTest(pair=good["pair"]):
                missing = edit["missing"]
                expected[edit["pair"]] = missing
                values = good["target"].values
                self.assertIn(missing, values)
                if _numbers(good) == _numbers(edit):
                    self.assertEqual((good["family"], missing), ("shaft", "height"))
                    self.assertRegex(edit["text"], r"\b(lengths?|long)\b")
                    ambiguous.append(edit["pair"])
                else:
                    self.assertCountEqual(
                        _numbers(edit), [abs(x) for k, x in values.items() if k != missing]
                    )
        self.assertEqual(omitted_fields(), expected)
        self.assertEqual(len(ambiguous), 12)
