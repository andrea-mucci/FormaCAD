import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from formacad.cli.dialog import main
from formacad.inspect.dialog import preview, review, start


class DialogReview(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.program = dict(
            solid="box",
            through=True,
            width=42,
            length=31,
            height=12,
            diameter=8,
            depth=12,
            center=[2, -4, 7],
        )
        self.source = self.write("source", self.program)
        first = self.write("first", dict(text="Increase the stock height", amount_mm=1))
        self.model = self.write("model", {})
        output = self.root / "start"
        start(self.source, first, output)
        self.pending = output / "pending.json"
        self.packet = json.loads(self.pending.read_text())
        self.follow = dict(text="Yes", pending_sha256=self.packet["pending_sha256"])
        self.second = self.write("second", self.follow)
        self.args = [self.source, self.pending, self.second, self.model]

    def write(self, name, obj):
        path = self.root / name
        path.write_text(json.dumps(obj))
        return path

    @patch("formacad.models.dialog.predict")
    def test_stop_before_inference_or_export(self, predict):
        for fields in (dict(cancel=True), dict(text="Please STOP!"), dict(text="Don’t change it")):
            self.write("second", dict(pending_sha256=self.packet["pending_sha256"], **fields))
            self.assertEqual(review(*self.args, self.root / "unused")["decision"], "stopped")
            with self.assertRaises(ValueError):
                review(*self.args, self.root / "unused", self.source)
        self.write("second", dict(pending_sha256=self.packet["pending_sha256"], cancel=1))
        with self.assertRaises(ValueError):
            review(*self.args, self.root / "unused")
        predict.assert_not_called()

    def test_abstain_and_limits(self):
        for args in [
            (1, "ask", 1, 0),
            (1, "length+", 1, 0),
            (True, "height+", 1, 0),
            (0, "height+", 1, 0),
            (-1, "height+", 1, 0),
            (1, "height+", 0.3, 0.4),
            (1, "height+", float("nan"), 0),
            (1, "height+", 1, False),
            (32, "diameter+", 1, 0),
            (12, "height-", 1, 0),
            (8, "diameter-", 1, 0),
        ]:
            self.assertIsNone(preview(self.program, *args))
        self.assertEqual(preview(self.program, 2, "width-", 0.6, 0.6)["proposed"]["width"], 40)
        self.assertEqual(self.program["width"], 42)

    @patch("formacad.models.dialog.predict", return_value=("ask", 0.9, 0.3))
    def test_byte_limits_before_prediction(self, predict):
        out = self.root / "long"
        first = self.write("long-first", dict(text="é" * 257, amount_mm=1))
        with self.assertRaises(ValueError):
            start(self.source, first, out)
        self.write("second", dict(self.follow, text="é" * 257))
        with self.assertRaises(ValueError):
            review(*self.args, out)
        predict.assert_not_called()
        self.write("second", dict(self.follow, text="é" * 256))
        self.assertEqual(review(*self.args, out)["decision"], "ask")
        predict.assert_called_once()

    @patch("formacad.models.dialog.predict", return_value=("ask", 0.9, 0.3))
    def test_no_reply_can_export_an_abstention(self, predict):
        out = self.root / "ask"
        self.assertEqual(review(*self.args, out)["decision"], "ask")
        with self.assertRaises(ValueError):
            review(*self.args, out, self.second)
        self.assertFalse(out.exists())

    @patch("formacad.models.dialog.predict", return_value=("height+", 0.8, 0.6))
    def test_recompute_and_reopen(self, predict):
        out = self.root / "preview"
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            main(["review", *map(str, self.args), str(out)])
        self.assertNotIn("Increase", captured.getvalue())
        predict.assert_called_once_with(self.model, ["Increase the stock height", "Yes"])
        self.assertFalse((out / "review/draft").exists())
        proposal = json.loads((out / "review/preview.json").read_text())
        self.assertEqual(proposal["linked_fields"], ["depth"])
        reply = self.write(
            "reply", dict(export_for_review=True, preview_sha256=proposal["preview_sha256"])
        )
        final = self.root / "final"
        result = review(*self.args, final, reply)
        self.assertFalse(result["approved"])
        self.assertTrue(result["exported_for_review"])
        verification = json.loads((final / "review/draft/verification.json").read_text())
        self.assertAlmostEqual(verification["measured"]["depth"], 13)
        # Same predicted edit cannot reuse a reply after either input changes.
        for path, replacement in [
            (self.source, dict(self.program, center=[2, -4, 8])),
            (self.pending, dict(self.packet, first=dict(self.packet["first"], amount_mm=2))),
            (self.second, dict(self.follow, pending_sha256="stale")),
            (self.second, dict(self.follow, text="Actually cancel")),
            (self.model, {"changed": True}),
        ]:
            original = path.read_bytes()
            path.write_text(json.dumps(replacement))
            rejected = self.root / "rejected"
            with self.assertRaises(ValueError):
                review(*self.args, rejected, reply)
            self.assertFalse(rejected.exists())
            path.write_bytes(original)
