import unittest
import numpy as np
from formacad.eval import real, solid_sections
from formacad.data.fusion_intake import betti


class SolidSections(unittest.TestCase):
    def setUp(self):
        self.block = np.zeros((32,) * 3, bool)
        self.block[4:10, 2:6, 2:6] = True

    def target(self, grid):
        return real.ends(grid), solid_sections.surface(grid), betti(grid)

    def test_only_predicted_ends_change_and_topology_can_break(self):
        raw = self.block
        masks = real.ends(raw)
        changed = masks.copy()
        changed[0, 20, 20] = True
        solid, fallback = solid_sections.replace_ends(raw, changed)
        self.assertFalse(fallback)
        self.assertEqual(np.argwhere(raw != solid).tolist(), [[4, 20, 20]])
        scores, _ = solid_sections.score_view(raw, [masks, changed], self.target(raw))
        self.assertEqual(scores[0], [1, 1, 1, 1, 1, 0, 0])
        self.assertEqual(scores[1][-3:], [0, 1, 0])
        reverse, _ = solid_sections.score_view(solid, [changed, masks], self.target(raw))
        self.assertEqual(reverse[1][-3:], [1, 0, 1])

    def test_actual_ends_are_recomputed(self):
        masks = real.ends(self.block)
        removed = masks.copy()
        removed[0] = False
        scores, _ = solid_sections.score_view(self.block, [masks, removed], self.target(self.block))
        self.assertEqual(scores[1][:3], [0.5, 0, 1])
        self.assertLess(scores[1][3], 1)

    def test_empty_or_single_slice_keeps_parent(self):
        for n in (0, 1):
            raw = self.block.copy()
            raw[4 + n :] = False
            result, fallback = solid_sections.replace_ends(raw, np.ones((2, 32, 32), bool))
            self.assertTrue(fallback)
            np.testing.assert_array_equal(raw, result)

    def test_failed_attempts_and_unequal_creator_counts(self):
        scores = np.zeros((2, 6, 4, len(solid_sections.METRICS)))
        scores[:, :, 2, 0] = 1
        report = solid_sections.summary(["a", "a", "b"], [dict(scores=scores), {}, {}])
        self.assertEqual(report["missing"], 2)
        self.assertEqual(report["paired"]["uniform_minus_raw"]["section_iou"]["mean"], 0.25)
        with self.assertRaises(ValueError):
            solid_sections.summary(["a", "b"], [dict(scores=scores[:1]), {}])

    def test_family_overlap_and_roles_are_not_fresh(self):
        rows = [
            dict(
                root="",
                split="test",
                mesh=dict(normalized_sha256=str(i)),
                provenance=dict(
                    creator_credit=str(i),
                    creator_id=str(i),
                    intended_use="evaluation_only",
                    rights=dict(local_evaluation="allow"),
                    family_id=str(i),
                ),
            )
            for i in range(210)
        ]
        rows[1]["provenance"]["family_id"] = "0"
        rows[2]["provenance"]["rights"]["local_evaluation"] = "deny"
        rows[3]["provenance"]["intended_use"] = "training"

        def group(i):
            return real.order("creator_credit:" + str(i))

        panel = solid_sections.remainder(rows, [dict(key="0", group=group(0))])
        self.assertEqual({r["key"] for r in panel}, set(map(str, range(210))) - {"0", "2", "3"})
        counts = solid_sections.exposure(rows, {"0"}, {group(i) for i in (0, 1, 4)})
        self.assertEqual(
            counts,
            dict(
                historical_groups=1,
                family_overlap_without_historical_group=1,
                other_overlap=0,
                no_recorded_overlap=1,
            ),
        )
