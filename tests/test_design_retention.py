"""Audit the fixed synthetic panel without a checkpoint or training generator."""

from collections import Counter
import unittest

from formacad.data.design_schema import ASSEMBLY_PROGRAMS, Program, required
from formacad.eval.design_retention import metadata, omitted_fields, records, spans
from formacad.kernel.design import validate
from formacad.models.design_text import parse


def _numbers(text):
    return [float(v) for v in parse(text, bindings=True, limit=192).numbers]


class RetentionPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = records()
        cls.pairs = list(zip(cls.rows[::2], cls.rows[1::2], strict=True))

    def test_strata(self):
        self.assertEqual(len(self.rows), 384)
        self.assertEqual(len({r["text"] for r in self.rows}), 384)
        kinds = ("ordinary", "retained", "corrected")
        reasons = ("withdrawn", "ambiguous", "conflict", "unsupported")
        variants = dict(shaft=48, ring=24, planter=6, plate=6)
        self.assertEqual(
            Counter((r["target"].ops, metadata(i)["kind"]) for i, (r, _) in enumerate(self.pairs)),
            {(ops, k): variants[ops[0]] // 3 for ops in ASSEMBLY_PROGRAMS for k in kinds},
        )
        cells, ordering = Counter(), Counter()
        corrections = set()
        for i, (r, _) in enumerate(self.pairs):
            m = metadata(i)
            cells[m["kind"], m["negative"]] += 1
            if m["kind"] == "corrected":
                corrections.add((r["family"], m["field"]))
                numbers = _numbers(r["text"])
                old_first = numbers.index(m["obsolete"]) < numbers.index(
                    r["target"].values[m["field"]]
                )
                ordering[m["negative"], old_first] += 1
        self.assertEqual(cells, {(k, n): 16 for k in kinds for n in reasons})
        self.assertEqual(ordering, {(n, side): 8 for n in reasons for side in (True, False)})
        self.assertEqual(
            corrections, {(ops[0], k) for ops in ASSEMBLY_PROGRAMS for k in required(ops)}
        )

    def test_targets_and_replacements(self):
        missing = {}
        designs = set()
        for i, (draft, refusal) in enumerate(self.pairs):
            with self.subTest(pair=i):
                program = draft["target"]
                validate(program)
                designs.add((program.ops, tuple(program.values.items())))
                m = metadata(i)
                field, reason = m["field"], m["negative"]
                active = program.values[field]
                for r in (draft, refusal):
                    self.assertEqual((r["pair"], r["cluster"], r["family"]), (i, i, program.ops[0]))
                self.assertEqual((draft["issue"], draft["missing"]), ("complete", None))
                self.assertIsNone(refusal["target"])
                if reason in {"withdrawn", "ambiguous"}:
                    missing[i] = field
                    self.assertEqual((refusal["issue"], refusal["missing"]), ("omission", field))
                else:
                    self.assertEqual((refusal["issue"], refusal["missing"]), (reason, None))
                self.assertEqual(m["withdrawn"], active if reason == "withdrawn" else None)

                # Reconstruct the active numbers from text, independently of
                # generation. Each span must be unique and unit-complete.
                live = spans(i)
                self.assertEqual(set(live), set(required(program.ops)))
                for key, clause in live.items():
                    self.assertEqual(draft["text"].count(clause), 1)
                    self.assertEqual(_numbers(clause), [program.values[key]])
                    if key not in {"ribs", "drains"}:
                        self.assertIn(" degrees" if key == "twist" else " mm", clause)
                before = _numbers(draft["text"])
                after = _numbers(refusal["text"])
                self.assertEqual(len(before), len(set(before)))
                self.assertEqual(len(after), len(set(after)))
                values = list(program.values.values())
                if m["kind"] == "corrected":
                    values.append(m["obsolete"])
                else:
                    self.assertIsNone(m["obsolete"])
                self.assertCountEqual(before, values)
                if reason == "conflict" and m["kind"] != "corrected":
                    self.assertEqual(len(after), len(before) + 1)
                    self.assertEqual([x for x in after if x in before], before)
                else:
                    self.assertEqual(before, after)
                # A stale reading or either side of a conflict must itself
                # yield a legal design when substituted for the named field.
                for alternate in set(after) - set(program.values.values()):
                    validate(Program(program.ops, {**program.values, field: alternate}))
        self.assertEqual(len(designs), 192)
        self.assertEqual(missing, omitted_fields())


if __name__ == "__main__":
    unittest.main()
