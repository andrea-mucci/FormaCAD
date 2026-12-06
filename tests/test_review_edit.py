import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from formacad.cli import review_edit
from formacad.data import metrology_panel
from formacad.eval import review_edit as study
from formacad.kernel import compound_stock


class ReviewEdit(unittest.TestCase):
    def test_linked_dimensions_and_exact_binding(self):
        program = dict(metrology_panel.recipe(4670000), solid="cylinder", through=True)
        program.update(length=program["width"], depth=program["height"])
        request = dict(field="width", from_mm=program["width"], to_mm=program["width"] + 1)
        preview = review_edit.propose(program, request)
        self.assertEqual(preview["linked_fields"], ["length"])
        self.assertEqual(preview["proposed"]["length"], request["to_mm"])
        self.assertFalse(preview["approved"])
        reply = dict(export_for_review=True, preview_sha256=preview["preview_sha256"])
        changed = dict(program, center=[1, 2, 3])
        with self.assertRaises(ValueError):
            review_edit.check_reply(review_edit.propose(changed, request), reply)
        for flag in (False, 1, "yes"):
            with self.assertRaises(ValueError):
                review_edit.check_reply(preview, dict(reply, export_for_review=flag))
        for field in ("depth", "length", "solid"):
            with self.assertRaises(ValueError):
                review_edit.propose(program, dict(request, field=field, from_mm=program[field]))

    def test_shared_shoulder_and_no_mutation(self):
        program = compound_stock.example(0)
        original = copy.deepcopy(program)
        request = dict(field="groups.pair.counterbore.depth", from_mm=3, to_mm=4)
        result = review_edit.propose(program, request)
        self.assertEqual(program, original)
        self.assertEqual(result["targeted_group_cuts"], 2)
        self.assertEqual(result["proposed"]["groups"]["pair"]["counterbore"]["depth"], 4)
        for value in (True, float("nan"), 10):
            with self.assertRaises(ValueError):
                review_edit.propose(program, dict(request, to_mm=value))

    def test_no_partial_publication_or_duplicate_fields(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, change, reply, output = [
                root / k for k in ("source", "change", "reply", "output")
            ]
            source.write_text('{"height": 1, "height": 2}')
            with self.assertRaises(ValueError):
                review_edit.read(source)
            program = compound_stock.example(1)
            request = dict(field="height", from_mm=program["height"], to_mm=40)
            source.write_text(json.dumps(program))
            change.write_text(json.dumps(request))
            preview = review_edit.propose(program, request)
            reply.write_text(
                json.dumps(dict(export_for_review=True, preview_sha256=preview["preview_sha256"]))
            )
            with (
                patch.object(compound_stock, "export", side_effect=ValueError),
                self.assertRaises(ValueError),
            ):
                review_edit.run(source, change, output, reply)
            self.assertEqual(list(output.iterdir()), [])

    def test_both_adapters_round_trip_and_known_limit(self):
        results = study.run(1)
        for row in results.values():
            self.assertEqual(row["failures"], 0)
            for key in (
                "step_matches",
                "stale_blocked",
                "mismatched_source_blocked",
                "invalid_geometry_blocked",
                "unsupported_blocked",
                "plausible_wrong_confirmation_accepted",
            ):
                self.assertEqual(row[key], 1)

    def test_shared_storage_boundary_preserves_training_import(self):
        from formacad.data import private_io
        from formacad.models import train_axial

        self.assertIs(train_axial.private_output, private_io.private_output)
        with TemporaryDirectory() as temp:
            repo = Path(temp) / "checkout"
            (repo / ".git").mkdir(parents=True)
            link = Path(temp) / "link"
            link.symlink_to(repo, target_is_directory=True)
            with self.assertRaises(ValueError):
                private_io.private_output(link / "private")
            output = Path(temp) / "private"
            private_io.private_output(output)
            with self.assertRaises(FileExistsError):
                private_io.private_output(output)
