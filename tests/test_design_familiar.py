"""Schema and contrast checks only. These tests do not score any model."""

from collections import Counter
import re
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program
from formacad.eval.design_familiar import records


class FamiliarRequestsTest(unittest.TestCase):
    def test_coverage(self):
        rows = records()
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({r["text"] for r in rows}), 96)
        self.assertEqual(rows, records())
        controls = rows[::2]
        self.assertEqual(
            Counter(r["family"] for r in controls),
            {"shaft": 24, "planter": 12, "ring": 6, "plate": 6},
        )
        self.assertEqual({r["target"].ops for r in controls}, set(ASSEMBLY_PROGRAMS))
        self.assertEqual(sum("spacer" in r["target"].ops for r in controls), 12)

    def test_controls_and_foils(self):
        rows = records()
        anchors = set()
        number = r"\d+(?:\.\d+)?"
        for pair, (control, foil) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
            with self.subTest(pair=pair):
                target = control["target"]
                self.assertIsInstance(target, Program)
                self.assertIsNone(foil["target"])
                for row, issue in ((control, "complete"), (foil, "unsupported")):
                    self.assertEqual(set(row), {"pair", "family", "issue", "text", "target"})
                    self.assertEqual(row["pair"], pair)
                    self.assertEqual(row["family"], target.ops[0])
                    self.assertEqual(row["issue"], issue)
                    self.assertNotRegex(row["text"], r"[{}\[\]|]")
                numbers = re.findall(number, control["text"])
                self.assertEqual(numbers, re.findall(number, foil["text"]))
                self.assertCountEqual([float(n) for n in numbers], target.values.values())
                self.assertRegex(numbers[0], r"^\d+\.\d{3}1$")
                self.assertEqual(float(numbers[0]), next(iter(target.values.values())))
                self.assertNotIn(numbers[0], anchors)
                anchors.add(numbers[0])
                for name, value in target.values.items():
                    unit = {"drains": "drains", "ribs": "raised", "twist": "degrees"}.get(
                        name, "mm"
                    )
                    self.assertIn(f"{value} {unit}", control["text"])

    def test_fit_dimensions(self):
        for row in records()[::2]:
            if row["family"] not in {"shaft", "ring"}:
                continue
            with self.subTest(pair=row["pair"]):
                fields = row["target"].values
                self.assertLess(2 * fields["tolerance"], fields["clearance"])
                self.assertLess(fields["clearance"], fields["wall"])
                if row["family"] == "shaft":
                    self.assertIn(f"barrel height {fields['height']} mm", row["text"])
                    self.assertIn(f"flange thickness {fields['flange']} mm", row["text"])
                    self.assertLess(2 * fields["height"], fields["span"])
                    self.assertLess(fields["span"] + 2 * fields["flange"], fields["length"])
