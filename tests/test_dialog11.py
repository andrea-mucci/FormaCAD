from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from cadbench import dialog11 as d, dialog11_eval as evaluation, edit11 as e, example9
from cadbench.wording7 import reference

ROOT = Path(__file__).resolve().parents[1]


class Conversation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = d.start(example9.target())
        cls.first = d.turn(cls.base, "Set hole Y to -8 mm")
        cls.second = d.turn(cls.first, "Set boss height to 6 mm")

    def test_memory_switch_and_replay(self):
        text = "Could you make the previous dimension -12 mm instead?"
        result = d.turn(self.second, text)
        row = result["history"][-1]
        self.assertEqual(row["route"], "neural")
        self.assertEqual(row["trace"]["slot"], "earlier")
        self.assertEqual(row["command"], "set parameter f1_y to -12 mm")
        self.assertEqual(row["changed_mm"], {"f1_y": -12, "f2_y": -12, "f3_y": 12})
        self.assertEqual(e.memory(result), ["f1_y", "f3_height"])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "session.json"
            path.write_text(json.dumps(result))
            self.assertEqual(d.load(path), result)
            changed = deepcopy(result)
            changed["history"][-1]["command"] = "set parameter f3_height to 12 mm"
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "differs"):
                d.load(path)

    def test_same_text_different_context(self):
        text = "Add two millimetres to it please"
        a = d.turn(self.first, text)
        b = d.turn(self.second, text)
        self.assertEqual(a["request"]["parameters"]["f1_y"], -6)
        self.assertEqual(b["request"]["parameters"]["f3_height"], 8)
        self.assertEqual(a["history"][-1]["trace"]["field"], "y")
        self.assertEqual(b["history"][-1]["trace"]["field"], "height")
        undone = d.turn(self.second, "undo")
        self.assertEqual(e.memory(undone), ["f1_y", None])
        self.assertEqual(d.turn(undone, text)["request"], a["request"])

    def test_ambiguity_and_pending(self):
        pending = d.turn(self.second, "Please set diameter to 13 mm")
        self.assertEqual(pending["pending"]["choices"], ["f1_diameter", "f3_diameter"])
        self.assertEqual(pending["request"], self.second["request"])
        self.assertEqual(pending["history"][-1]["route"], "neural")
        corrected = d.turn(pending, "hole")
        self.assertEqual(corrected["request"]["parameters"]["f1_diameter"], 13)
        self.assertEqual(corrected["history"][-1]["route"], "grammar")

    def test_failure_retains_canonical_command(self):
        state = d.turn(self.second, "Could you make the previous dimension 720 mm instead?")
        self.assertEqual(state["status"], "refused")
        self.assertEqual(state["history"][-1]["command"], "set parameter f1_y to 720 mm")
        for key in ("undo", "request", "focus", "pending"):
            self.assertEqual(state[key], self.second[key])
        with self.assertRaises(ValueError):
            d.reviewed(state)
        # No attempt to substitute a different reading for an explicit failed edit.
        with patch.object(e, "predict", side_effect=AssertionError):
            self.assertEqual(d.turn(state, "set parameter f1_y to 1200 mm")["status"], "refused")
            self.assertEqual(d.turn(state, "set hole y to 10 mm")["status"], "applied")

    def test_guards_and_unit_copy(self):
        for text in (
            "Do not raise it by 3",
            "Make it 2 mm or 4 mm",
            "Set it to 2 mm mm",
            "Make it 3 cubits",
            "Move it left by 1 and up by 2",
            "Could you increase that by -2 mm?",
            "Make it 5,5 mm",
            "Set it to 1/0 inch",
            "Is that 11 mm?",
            "Move the boss on an angle of 7 degrees",
        ):
            with self.subTest(text=text):
                self.assertEqual(d.turn(self.second, text)["status"], "refused")
        self.assertEqual(
            e.tokenize("Use minus half an inch for it", self.base["request"])[1], "-0.5 in"
        )
        self.assertEqual(
            d.turn(self.second, "Move the hole left by 3 mm")["request"]["parameters"]["f1_x"], -39
        )

    def test_low_scores_decline(self):
        neutral = [
            torch.full((1, len(labels)), 1 / len(labels))
            for labels in (e.ACTIONS, e.SLOTS, e.FIELDS)
        ]
        with patch.object(e, "scores", return_value=neutral):
            result = d.turn(self.first, "Add two millimetres to it please")
        self.assertEqual(result["status"], "refused")
        self.assertIn("Uncertain", result["reply"])

    def test_longer_design_and_pocket_alias(self):
        q = reference(
            [
                ("hole", -46, 0, 8),
                ("hole", -25, 0, 8),
                ("rectangle", 0, 0, 12, 12),
                ("boss", 23, 0, 12, 5),
                ("pocket", 45, 0, 12, 3),
            ]
        )
        state = d.turn(d.start(q), "Set pocket depth to 4 mm")
        self.assertEqual(state["focus"], "f5_recess")
        updated = d.turn(state, "Add two millimetres to it please")
        self.assertEqual(updated["request"]["parameters"]["f5_recess"], 6)
        self.assertEqual(updated["history"][-1]["route"], "neural")

    def test_published_counts_and_model(self):
        report = json.loads((ROOT / "results/gen11/dialog.json").read_text())
        memory, training = evaluation.diagnostic()
        self.assertEqual(report["memory"], memory)
        self.assertEqual(report["training"], training)
        self.assertGreater(memory["full"]["implicit_field"], memory["masked"]["implicit_field"])
        for name in ("paraphrases", "branches"):
            group = report[name]
            self.assertEqual(evaluation.summarize(group["rows"]), group)
            self.assertEqual(group["gen11"]["wrong_applied"], 0)
        self.assertEqual(report["legacy"]["gen11"], {"correct": 40, "solids": 17})
