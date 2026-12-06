import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from formacad.kernel import compound_stock as stock


class CompoundStockTests(unittest.TestCase):
    def test_linked_edit_reopens_and_preserves_source(self):
        for index in (0, 1, 3, 4):
            original = stock.example(index)
            saved = copy.deepcopy(original)
            modified = stock.edit(
                original,
                width=115,
                height=35,
                center=[-9, 12, -30],
                groups={"pair": {"diameter": 8}},
            )
            self.assertEqual(original, saved)
            if modified["solid"] == "cylinder":
                self.assertEqual(modified["length"], 115)
            with TemporaryDirectory() as temp:
                folder = Path(temp) / "review"
                report = stock.export(modified, folder)
                self.assertTrue(report["review_required"])
                self.assertEqual(report["stage"], "STEP round-trip")
                self.assertLessEqual(report["max_bound_error_mm"], stock.TOL)
                self.assertEqual(report["genus"], 2 * int(index % 3 != 0) + int(index % 4 == 0))
                self.assertEqual(json.loads((folder / "program.json").read_text()), modified)
                with self.assertRaises(FileExistsError):
                    stock.export(modified, folder)
            modified["groups"]["pair"]["offsets"][0][0] = 8
            self.assertEqual(original, saved)

    def test_fail_closed(self):
        source = stock.example(1)
        for patch in (
            dict(diameter=True),
            dict(depth=float("nan")),
            dict(depth=3),
            dict(counterbore=dict(diameter=3, depth=1)),
            dict(offsets=[[27, 27], [27, 27]]),
            dict(offsets=[[source["width"] * 0.4, source["width"] * 0.4]]),
            dict(offsets=[[0, 16]]),
            dict(offsets=[]),
            dict(extra=2),
            dict(offsets=[[i, 0] for i in range(33)]),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                stock.edit(source, groups={"pair": patch})
        for patch in (dict(height=7), dict(length=13), dict(groups={"absent": {}})):
            with self.assertRaises(ValueError):
                stock.edit(source, **patch)

    def test_wall_match_detects_equal_volume_and_genus_wrong_offset(self):
        source = stock.example(2)
        shape = stock.build(source)
        moved = stock.edit(source, groups={"single": {"offsets": [[1, 17]]}})
        with self.assertRaisesRegex(ValueError, "changed geometry"):
            stock.check_shape(moved, shape)
        changed = stock.edit(source, groups={"single": {"depth": "through"}})
        with self.assertRaisesRegex(ValueError, "wrong topology"):
            stock.check_shape(changed, shape)
