"""Contract checks for the synthetic text-only training and evaluation inputs."""

from collections import Counter
import hashlib
import json
import unittest

from formacad.data import design_requests as train
from formacad.data.design_schema import PROGRAMS
from formacad.eval import design_cases as panel
from formacad.kernel import design
from formacad.models import design_text


class DesignCases(unittest.TestCase):
    def check_request(self, item, seen, bases, *, held):
        self.assertNotIn(item.text, seen)
        seen.add(item.text)
        request = design_text.parse(item.text)
        self.assertLessEqual(len(request.tokens), 112)
        self.assertEqual(len(item.roles), len(request.positions))
        if item.target is None:
            self.assertEqual(set(item.roles), {"ignore"})
            return
        target = item.target
        self.assertEqual(design_text.assemble(request, target.ops, item.roles).program, target)
        design.validate(target)
        family = target.ops[0]
        anchor = train.ANCHOR[family][0]
        primary = round(10 * target.values[anchor])
        secondary = "width" if family == "plate" else "diameter"
        identity = (family, primary, target.values[secondary])
        self.assertNotIn(identity, bases)
        bases.add(identity)
        self.assertEqual(primary % 7 == 3, held)

    def test_training_contract(self):
        seen, bases, ops = set(), set(), set()
        asks = Counter()
        self.assertEqual(train.TRAIN_SIZE, 60000)
        # Sample both ends, including the final ranks of each family's permutation.
        for i in (*range(300), *range(59700, 60000)):
            item = train.example(i)
            self.assertEqual(item, train.example(i))
            self.check_request(item, seen, bases, held=False)
            if item.target:
                ops.add(item.target.ops)
            else:
                asks[train.FAMILIES[i % 3]] += 1
        self.assertEqual(asks, dict.fromkeys(train.FAMILIES, 30))
        self.assertEqual(ops, set(PROGRAMS) - {panel.COMPOSED})
        self.assertNotIn(panel.COMPOSED, train.VARIANTS["planter"])

    def test_frozen_panel(self):
        seen, bases = set(), set()
        digest = hashlib.sha256()
        for split, n in panel.SIZES.items():
            families = Counter()
            for i in range(n):
                item = panel.case(split, i)
                self.check_request(item, seen, bases, held=True)
                self.assertEqual(
                    item.target is None, split in {"missing", "conflict", "unsupported"}
                )
                if item.target:
                    families[item.target.ops[0]] += 1
                    self.assertEqual(item.target.ops == panel.COMPOSED, split == "composition")
                data = (
                    split,
                    i,
                    item.text,
                    item.roles,
                    item.target.to_dict() if item.target else None,
                )
                digest.update(json.dumps(data, sort_keys=True).encode())
            if split in {"ordinary", "wording"}:
                self.assertEqual(families, dict.fromkeys(train.FAMILIES, 200))
        self.assertEqual((len(seen), len(bases)), (1950, 1500))
        self.assertEqual(
            digest.hexdigest(), "1d50f1d51122b8d8ce52a7019370c4779e296c48a49ad4bcf2c77a3554b56e8c"
        )

    def test_boundaries_fail_closed(self):
        for i in (-1, True, 1.5, 60000):
            with self.assertRaises(ValueError):
                train.example(i)
        for split, n in panel.SIZES.items():
            for i in (-1, True, 1.5, n):
                with self.assertRaises(ValueError):
                    panel.case(split, i)
        with self.assertRaises(ValueError):
            panel.case("train", 0)
