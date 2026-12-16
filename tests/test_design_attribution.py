"""Integrity checks for the synthetic attribution requests, independent of any model."""

from collections import Counter
import re
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program, required
from formacad.eval.design_attribution import omitted_fields, records, spans, swaps
from formacad.kernel.design import validate


def _numbers(text):
    return re.findall(r"\d+(?:\.\d+)?", text)


class AttributionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = records()
        cls.full = cls.rows[::2]
        cls.negatives = cls.rows[1::2]

    def test_population(self):
        self.assertEqual(len(self.rows), 384)
        self.assertEqual(len({row["text"] for row in self.rows}), 384)
        self.assertEqual(self.rows, records())
        self.assertEqual(
            Counter(row["family"] for row in self.full),
            dict(shaft=96, planter=48, plate=24, ring=24),
        )
        self.assertEqual(
            Counter(row["cluster"] for row in self.full),
            {i: 2 if i < 72 else 1 for i in range(120)},
        )
        counts = Counter(
            (pos["target"].ops, neg["issue"]) for pos, neg in zip(self.full, self.negatives)
        )
        self.assertEqual({ops for ops, _ in counts}, set(ASSEMBLY_PROGRAMS))
        for ops in ASSEMBLY_PROGRAMS:
            expected = {"shaft": 16, "planter": 2, "plate": 2, "ring": 8}[ops[0]]
            for issue in ("omission", "conflict", "unsupported"):
                self.assertEqual(counts[ops, issue], expected)
        self.assertEqual(
            Counter(neg["issue"] for neg in self.negatives),
            dict(omission=64, conflict=64, unsupported=64),
        )

    def test_pairs_and_geometry(self):
        omissions = omitted_fields()
        self.assertEqual(len(omissions), 64)
        suffixes = {}
        for pair, (pos, neg) in enumerate(zip(self.full, self.negatives)):
            with self.subTest(pair=pair):
                self.assertEqual(
                    set(pos), {"pair", "cluster", "family", "text", "issue", "target", "missing"}
                )
                self.assertEqual(set(neg), set(pos))
                self.assertEqual((pos["pair"], neg["pair"]), (pair, pair))
                self.assertEqual(pos["cluster"], neg["cluster"])
                self.assertEqual(pos["cluster"], pair // 2 if pair < 144 else pair - 72)
                self.assertEqual(pos["family"], neg["family"])
                self.assertEqual(pos["issue"], "complete")
                self.assertIsNone(pos["missing"])
                self.assertIsNone(neg["target"])
                target = pos["target"]
                self.assertIsInstance(target, Program)
                self.assertEqual(pos["family"], target.ops[0])
                validate(target)
                nums = _numbers(pos["text"])
                self.assertEqual(_numbers(neg["text"]), nums)
                self.assertCountEqual(
                    [float(n) for n in nums], [abs(v) for v in target.values.values()]
                )
                self.assertIn("mm", pos["text"])
                key = "length" if pos["family"] == "plate" else "diameter"
                literal = str(target.values[key])
                self.assertRegex(literal, r"^\d+\.\d{3}$")
                self.assertIn(literal, nums)
                self.assertEqual(suffixes.setdefault(literal[-3:], pos["cluster"]), pos["cluster"])
                if neg["issue"] == "omission":
                    self.assertIn(neg["missing"], required(target.ops))
                    self.assertEqual(omissions[pair], neg["missing"])
                else:
                    self.assertIsNone(neg["missing"])
                    self.assertNotIn(pair, omissions)
        self.assertEqual(len(suffixes), 120)

    def test_thickness_swaps(self):
        self.assertEqual(swaps(), [(i, i + 1) for i in range(0, 144, 2)])
        for i, j in swaps():
            with self.subTest(left=i):
                left, right = self.full[i], self.full[j]
                self.assertEqual(left["cluster"], right["cluster"])
                self.assertEqual(left["target"].ops, right["target"].ops)
                self.assertEqual(_numbers(left["text"]), _numbers(right["text"]))
                self.assertCountEqual(left["text"].split(), right["text"].split())
                a, b = left["target"].values, right["target"].values
                other = "shell" if i < 96 else "floor"
                self.assertEqual({k for k in a if a[k] != b[k]}, {"wall", other})
                self.assertEqual((a["wall"], a[other]), (b[other], b["wall"]))
                # Reversing the two labels again must recover the original text.
                if i < 96:
                    cues = spans(i)
                    names = [
                        re.search(
                            r"\b(?:bush(?:ing)?(?: barrel)? wall|housing (?:tube )?(?:wall|shell))\b",
                            cues[k],
                        ).group()
                        for k in ("wall", "shell")
                    ]
                else:
                    names = [
                        re.search(
                            r"\b(?:side wall|vertical wall|pot wall)\b", left["text"]
                        ).group(),
                        re.search(r"\b(?:bottom|base|pot floor)\b", left["text"]).group(),
                    ]
                a_label, b_label = names
                changed = left["text"].replace(a_label, "<label>", 1).replace(b_label, a_label, 1)
                self.assertEqual(changed.replace("<label>", b_label), right["text"])

    def test_shaft_spans(self):
        self.assertEqual(set(k for i, k in omitted_fields().items() if i < 96), set(spans(0)))
        for i, row in enumerate(self.full[:96]):
            with self.subTest(pair=i):
                cues, found = spans(i), []
                values = row["target"].values
                self.assertEqual(len(cues), 9)
                self.assertEqual(set(cues), set(values))
                for field, phrase in cues.items():
                    self.assertEqual(row["text"].count(phrase), 1)
                    self.assertEqual([float(n) for n in _numbers(phrase)], [values[field]])
                    self.assertRegex(phrase, r"[a-zA-Z]{3}")
                    start = row["text"].index(phrase)
                    found.append((start, start + len(phrase)))
                found.sort()
                self.assertTrue(all(b <= c for (_, b), (c, _) in zip(found, found[1:])))
        with self.assertRaises(ValueError):
            spans(96)

    def test_turn_direction(self):
        turns = Counter()
        for row in self.full:
            values = row["target"].values
            if "twist" in values:
                direction = "clockwise" if values["twist"] < 0 else "counterclockwise"
                self.assertIn(
                    f"{abs(values['twist']):g} degrees {direction} from base to rim", row["text"]
                )
                self.assertIn("from above", row["text"])
                turns[direction] += 1
        self.assertEqual(turns, dict(clockwise=12, counterclockwise=12))


if __name__ == "__main__":
    unittest.main()
