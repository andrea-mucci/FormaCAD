"""Language transfer must preserve targets, quantities and case pairing."""

import unittest
from unittest.mock import patch

from formacad.models import design_text
from scripts import design_transfer, train_variation


class LanguageIntervention(unittest.TestCase):
    def test_masking_is_fixed_and_preserves_every_number_and_unit(self):
        r = design_text.parse("Planter, 12 ribs, 5 cm high, 77 mm, +90 deg")
        for i in range(100):
            masked = train_variation.hide(r, i)
            self.assertEqual(masked, train_variation.hide(r, i))
            self.assertEqual(masked.numbers, r.numbers)
            self.assertEqual(masked.positions, r.positions)
            for original, new in zip(r.tokens, masked.tokens, strict=True):
                if original in ("<number>", "mm", "cm", "deg"):
                    self.assertEqual(original, new)

    def test_separate_intervention_requires_authorized_worker(self):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("sys.argv", ["train_variation", "unused", "--temporary", "--train"]),
            patch.object(train_variation, "release") as release,
        ):
            with self.assertRaises(RuntimeError):
                train_variation.main()
            release.assert_not_called()

    def test_paired_fresh_and_exposed_panels(self):
        rows = list(design_transfer.panel())
        self.assertEqual(len(rows), 630)
        self.assertEqual(len({x.text for _, _, _, x, _ in rows}), 630)
        self.assertEqual([x[0] for x in rows[:180]], ["blind"] * 120 + ["negative"] * 60)
        with self.assertRaises(ValueError):
            design_transfer.paired([{"split": "blind", "index": 0}], [])

    def test_clarification_does_not_log_request(self):
        import contextlib
        from io import StringIO
        import json
        from pathlib import Path
        import tempfile
        from formacad.cli import design

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "refused"
            stream = StringIO()
            result = design_text.Proposal(None, "missing-clearance")
            record = dict(unknown=0, tokens=5, vocabulary=139)
            with (
                patch.object(design, "generate", return_value=(result, record)),
                contextlib.redirect_stdout(stream),
            ):
                design.main(["--request", "hidden", "--weights", "local", "--output", str(output)])
            outcome = json.loads(stream.getvalue())
            self.assertEqual(outcome["decision"], "ask")
            self.assertEqual(outcome["unknown_rate"], 0.0)
            self.assertIn("clearance", outcome["question"])
            self.assertNotIn("hidden", stream.getvalue())
            self.assertFalse(output.exists())
