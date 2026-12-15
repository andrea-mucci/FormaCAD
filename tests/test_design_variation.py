"""Contracts for the wording-only design request variant."""

from collections import Counter
from decimal import Decimal
import unittest

from formacad.data import design_requests as source
from formacad.data import design_variation as variant
from formacad.models.design_text import assemble, parse


def _quantities(request, family):
    """Compare ask cases despite changes in order, units and optional corner count."""
    amounts = Counter()
    for raw, pos in zip(request.numbers, request.positions, strict=True):
        unit = request.tokens[pos + 1] if pos + 1 < len(request.tokens) else ""
        if unit in {"mm", "cm"}:
            amounts["mm", Decimal(raw) * (10 if unit == "cm" else 1)] += 1
        elif unit == "deg":
            amounts["deg", Decimal(raw)] += 1
        elif family == "plate" and raw == "4":
            continue
        elif family == "planter" and raw.isdigit():
            amounts["count", int(raw)] += 1
        else:
            raise AssertionError(f"unlabelled measurement {raw!r}")
    return amounts


class DesignVariationTest(unittest.TestCase):
    def test_index_contract(self):
        self.assertEqual(source.TRAIN_SIZE, variant.TRAIN_SIZE)
        for i in (-1, True, 1.0, variant.TRAIN_SIZE):
            with self.assertRaises(ValueError):
                variant.example(i)
        for i in (0, 1, 2, 10327, variant.TRAIN_SIZE - 1):
            self.assertEqual(variant.example(i), variant.example(i))

    def test_block_contract(self):
        # Cover the boundary blocks and all family/issue strata without making
        # routine unit tests regenerate the whole training corpus.
        for start in (0, variant.TRAIN_SIZE - 240):
            kept = Counter()
            for i in range(start, start + 240):
                baseline = source.example(i)
                row = variant.example(i)
                if row.text == baseline.text:
                    self.assertEqual(row, baseline)
                    kept[i % 60] += 1
                family = source.FAMILIES[i % 3]
                request = parse(row.text)
                self.assertLessEqual(len(request.tokens), 104, i)
                self.assertEqual(len(row.roles), len(request.positions), i)
                self.assertEqual(row.target, baseline.target, i)
                self.assertEqual(
                    _quantities(parse(baseline.text), family), _quantities(request, family), i
                )
                if row.target is None:
                    self.assertEqual(set(row.roles), {"ignore"}, i)
                    if i % 20 == 2:
                        extra = next(s for s in source._EXTRAS if s in baseline.text)
                        forms = (extra, *variant._EXTRAS[extra])
                        self.assertTrue(any(s in row.text.lower() for s in forms), i)
                else:
                    proposal = assemble(request, row.target.ops, row.roles)
                    self.assertEqual(proposal.program, baseline.target, i)
            self.assertEqual(kept, Counter(range(60)))


if __name__ == "__main__":
    unittest.main()
