"""Exercise conversation state transitions, replay and edited CAD round trips."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cadbench import (
    affine,
    dialog10 as d,
    dialog10_eval as evaluation,
    example9,
    import_cq,
    import_fc,
)
from cadbench.design import build, compare_shapes
from cadbench.unified_geometry import oracle

ROOT = Path(__file__).resolve().parents[1] / "results/gen10"


def cli(*args):
    with (
        patch("sys.argv", ["dialog10", *map(str, args)]),
        redirect_stdout(io.StringIO()),
        redirect_stderr(io.StringIO()),
    ):
        d.main()


class Conversation(unittest.TestCase):
    def test_live_chain_and_undo(self):
        initial = d.start(example9.target())
        first = d.turn(initial, "Link boss y to opposite of window y")
        self.assertEqual(first["history"][-1]["changed_mm"], {})
        changed = d.turn(first, "Set the hole y to −1/2 inch")
        self.assertEqual(
            changed["history"][-1]["changed_mm"], {"f1_y": -12.7, "f2_y": -12.7, "f3_y": 12.7}
        )
        prior = d.turn(changed, "undo")
        self.assertEqual(prior["request"], first["request"])
        self.assertEqual(prior["focus"], "f3_y")
        self.assertEqual(initial["history"], [])
        self.assertEqual(d.turn(prior, "set it to 3")["status"], "refused")
        independent = d.turn(prior, "unlink it")
        self.assertEqual(independent["request"]["parameters"]["f3_y"], -7)

    def test_questions_preserve_unapplied_edit(self):
        first = d.start(example9.target())
        question = d.turn(first, "Set width to 14")
        self.assertEqual(question["pending"]["choices"], ["f2_width", "width"])
        bad = d.turn(question, "not sure")
        self.assertEqual(bad["pending"], question["pending"])
        self.assertEqual(bad["request"], first["request"])
        with self.assertRaises(ValueError):
            d.reviewed(bad)
        self.assertEqual(d.reviewed(d.turn(bad, "cancel")), first["request"])
        self.assertEqual(d.reviewed(d.turn(bad, "window"))["parameters"]["f2_width"], 14)

    def test_failure_is_transactional(self):
        state = d.turn(d.start(example9.target()), "set hole y to 8")
        for text in [
            "link hole y to window y",
            "link plate width to hole diameter",
            "set window x to -36",
            "set hole diameter to 5 mm and move the boss",
            "set hole diameter to 5 cm mm",
            "increase it by -1 mm",
            "link window x to hole x plus hole x",
            "link boss y to -0 * hole y",
            "set it to 1/0 inch",
            "set it to nan",
            "increase it by 2 mm and undo",
        ]:
            with self.subTest(text=text):
                failed = d.turn(state, text)
                self.assertEqual(failed["status"], "refused")
                for key in ("request", "pending", "undo", "focus"):
                    self.assertEqual(failed[key], state[key])
                with self.assertRaises(ValueError):
                    d.reviewed(failed)

    def test_ambiguous_literal_and_shared_field(self):
        request = example9.target()
        request["features"][1]["x"] = 0
        del request["parameters"]["f2_x"]
        state = d.start(request)
        self.assertEqual(d.turn(state, "set x to -30")["status"], "refused")
        self.assertEqual(d.turn(state, "set its diameter to 10")["status"], "refused")
        self.assertEqual(d.turn(state, "set feature 1 x to -30")["status"], "applied")
        request["features"][2]["diameter"] = "f1_diameter"
        del request["relations"]["f3_diameter"]
        with self.assertRaisesRegex(ValueError, "separate name"):
            d.start(request)

    def test_cli_branch_replay_and_save(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            paths = [base / f"{i}.json" for i in range(7)]
            paths[0].write_text(json.dumps(example9.target()))
            cli("start", paths[0], paths[1])
            cli("say", paths[1], "set diameter to 1 cm", paths[2])
            with self.assertRaises(SystemExit):
                cli("save", paths[2], paths[3])
            self.assertFalse(paths[3].exists())
            cli("say", paths[2], "hole", paths[3])
            cli("save", paths[3], paths[4])
            self.assertEqual(
                affine.expand_parameters(json.loads(paths[4].read_text()))["f3_diameter"], 10
            )
            with self.assertRaises(SystemExit):
                cli("say", paths[3], "set it to -1", paths[5])
            self.assertEqual(d.load(paths[5])["status"], "refused")
            with self.assertRaises(SystemExit):
                cli("start", paths[0], paths[3])
            stale = json.loads(paths[3].read_text())
            stale["request"]["parameters"]["f1_diameter"] = 12
            paths[6].write_text(json.dumps(stale))
            with self.assertRaisesRegex(ValueError, "replay"):
                d.load(paths[6])

    def test_demo_reimports(self):
        base = ROOT / "conversation"
        request = d.reviewed(d.load(base / "session.json"))
        native = base / "native"
        exported = json.loads((native / "request.json").read_text())
        self.assertEqual(request | dict(edits=exported["edits"]), exported)
        with TemporaryDirectory() as directory:
            for graph in [
                import_cq.extract(native / "part.py"),
                import_fc.extract(native / "part.FCStd", Path(directory) / "reference.brep"),
            ]:
                for edit in [{}, *exported["edits"]]:
                    self.assertTrue(
                        compare_shapes(build(graph, edit or None)[0], oracle(request, edit))["ok"]
                    )

    def test_recorded_benchmark(self):
        result = evaluation.benchmark()
        self.assertEqual(
            json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
            (ROOT / "dialog.json").read_text(),
        )
        self.assertEqual(result["passed"], result["sessions"])
        self.assertEqual(result["matching"], result["solids"])
        self.assertEqual(result["paraphrases"]["wrong_applied"], 0)
