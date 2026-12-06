import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from formacad.eval import real


def row(owner, mesh, role="evaluation_only", credit=None):
    return dict(
        split="train",
        mesh=dict(normalized_sha256=mesh),
        provenance=dict(creator_id=owner, creator_credit=credit or owner, intended_use=role),
    )


class RealTests(unittest.TestCase):
    def test_roles_aliases_and_order(self):
        rows = [
            row("a", "1"),
            row("B", "2"),
            row("c", "3"),
            row("c", "4"),
            row("d", "5", credit=" A "),
            row("d", "6", "train"),
            row("B", "2"),
        ]
        selected, counts = real.select(rows, 2, 2)
        self.assertEqual(real.select(rows[::-1], 2, 2), (selected, counts))
        self.assertEqual(counts["eligible"], 3)
        self.assertEqual(counts["creators"], 2)
        self.assertEqual({r["provenance"]["creator_id"] for _, r in selected}, {"B", "c"})
        with self.assertRaises(ValueError):
            real.select(rows, 4, 2)

    def test_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            panel = root / "panel.json"
            real.write(panel, {"private": True})
            (root / "panel.sha256").write_text(real.file_hash(panel))
            panel.write_text("this must not be parsed")
            with self.assertRaisesRegex(ValueError, "changed evaluation input"):
                real.frozen(root)

    def test_creator_weights_and_pairing(self):
        values = [[0.0, 1.0, 1.0], [0.0, 1.0, 1.0], [1.0, 2.0, 1.0]]
        intervals = real.bootstrap(["a", "a", "b"], values)
        self.assertEqual(intervals, [[0.5, 0.0, 1.0], [1.5, 1.0, 2.0], [1.0, 1.0, 1.0]])

    def test_digital_topology(self):
        block = np.ones((5, 5, 5), bool)
        self.assertEqual(real.solid_topology(block), (1, 0, 0))
        block[2, 2, 2] = False
        self.assertEqual(real.solid_topology(block), (1, 0, 1))
        block[:, 2, 2] = False
        self.assertEqual(real.solid_topology(block), (1, 1, 0))
        self.assertEqual(real.topology(block[0]), (1, 1))
        block[:, :, 2] = False
        self.assertEqual(real.solid_topology(block), (2, 0, 0))
        self.assertEqual(real.topology(block[0]), (2, 0))

    def test_failure_denominators_and_private_groups(self):
        from formacad.eval.baselines import RUNGS

        score = dict(
            section_iou=1.0,
            exact_sections=1.0,
            exact_solid=1.0,
            errors=[2.0, 3.0, 4.0],
            held=False,
            confidence=1.0,
        )
        seed = dict.fromkeys(RUNGS, score)
        result = real.ladder_summary(["private_alpha", "private_beta"], [[seed, seed], None])
        self.assertNotIn("private_", str(result))
        for rung in RUNGS:
            metrics = result["rungs"][rung]
            self.assertEqual(metrics["section_iou"]["mean"], 0.5)
            self.assertEqual(metrics["mae_xyz"], score["errors"])
            self.assertEqual(metrics["risk"][-1]["coverage"], 0.5)
            self.assertEqual(metrics["risk"][-1]["risk"], 0.0)

    def test_gate_and_redacted_cli(self):
        with self.assertRaises(ValueError):
            real.ladder(None, None, None, None, None, 1, False)
        with self.assertRaises(ValueError):
            real.ladder_one((None, None, None, False))
        with self.assertRaises(ValueError):
            real.registered(None)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            real.main(["private_unknown_command"])
        self.assertNotIn("private_", stderr.getvalue())

    def test_full_private_freeze_and_overlap_rejection(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "index.jsonl"
            listing = root / "indexes"
            listing.write_text(str(root))
            rows = [row(str(i), str(i)) for i in range(200)] + [row("other", "training", "train")]
            index.write_text("\n".join(map(json.dumps, rows)))
            training = root / "training.json"
            real.write(training, dict(rows=[dict(key="training")]))
            counts = real.freeze(listing, [training], root / "frozen")
            self.assertEqual(counts["attempts"], 200)
            self.assertEqual(len(real.frozen(root / "frozen")), 200)
            with self.assertRaises(FileExistsError):
                real.freeze(listing, [training], root / "frozen")
            training.write_text(json.dumps(dict(rows=[dict(key="0")])))
            with self.assertRaises(ValueError):
                real.freeze(listing, [training], root / "overlap")

    def test_end_metric_counts_small_holes_and_both_slices(self):
        grid = np.zeros((32, 32, 32), bool)
        grid[2:30] = True
        target = real.ends(grid)
        pred = target.copy()
        pred[1, 12, 12] = False
        result = real.measure(pred, target)
        self.assertEqual(result["exact_sections"], 0.0)
        self.assertAlmostEqual(result["section_iou"], 1.0 - 1.0 / 2048)

    def test_recomputed_summary_detects_changes(self):
        real.same_report({"values": [1.0 + 1e-14, True]}, {"values": [1.0, True]})
        for changed in (
            {"values": [1.01, True]},
            {"values": [1.0, 1]},
            {"extra": 0},
            {"values": []},
        ):
            with self.assertRaises(ValueError):
                real.same_report(changed, {"values": [1.0, True]})
