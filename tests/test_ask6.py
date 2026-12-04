from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from cadbench import ask6, ask6_pairs, ask6_train, policy5


class Clarification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompt = "Plate 128 mm by 91 mm by 7 mm. Put in a slot running up the page, centered at X 26 mm, Y 18 mm, length 21 mm and width 7 mm."
        cls.pair = ask6_pairs.pair("slot_y", "slot_x")

    def test_decision_preserves_graph_and_options(self):
        before = policy5.apply(self.prompt, self.pair)
        saved = deepcopy(before)
        self.assertTrue(before["clarification"])
        a = ask6.apply(self.prompt, before)
        self.assertEqual(before, saved)
        self.assertEqual(a["request"], before["request"])
        self.assertEqual(a["candidates"], before["candidates"])
        self.assertEqual(a["questions"], ["Check dimensions."])
        self.assertEqual(a["policy"]["action"], "resolve")
        self.assertIsNone(a["clarification"])
        self.assertTrue(a["review_required"])
        json.dumps(a, allow_nan=False)

    def test_weights_and_cutoff_control_decision(self):
        a = policy5.apply(self.prompt, self.pair)
        net, _ = ask6.load()
        with patch.object(ask6, "load", return_value=(net, 1.01)):
            self.assertTrue(ask6.apply(self.prompt, a)["clarification"])
        reverse = ask6_pairs.pair("slot_x", "slot_y")
        self.assertTrue(
            ask6.apply(self.prompt, policy5.apply(self.prompt, reverse))["clarification"]
        )

    def test_refuse_different_bindings_or_multiple_changes(self):
        for key in ("binding", "feature", "reading"):
            a = deepcopy(policy5.apply(self.prompt, self.pair))
            c = a["candidates"][1]
            if key == "binding":
                c["bindings"] = list(reversed(c["bindings"]))
            elif key == "feature":
                c["request"]["features"][0]["mirror"] = "both"
            else:
                c["reading"] = "alternate"
            self.assertTrue(ask6.apply(self.prompt, a)["clarification"])

    def test_uncertainty_can_restore_choice(self):
        prompt = self.prompt.replace(
            "slot running up the page", "vertical slot, direction tentative"
        )
        a = policy5.apply(prompt, self.pair)
        self.assertFalse(a["clarification"])
        b = ask6.apply(prompt, a)
        self.assertTrue(b["clarification"]["required"])
        self.assertEqual(b["policy"]["action"], "ask")
        self.assertEqual(b["questions"][0], b["clarification"]["question"])

    def test_calibration_can_disable_resolution(self):
        self.assertGreater(
            ask6_train.threshold([dict(eligible=True, prediction="x", label="y", score=1.0)]), 1.0
        )

    def test_saved_pair_evaluation(self):
        saved = json.loads((ask6_train.OUT.parent / "ask6-pairs.json").read_text())
        self.assertEqual(ask6_pairs.run(), saved)
        self.assertEqual(saved["summary"]["gen6"]["unsafe_direct"], 0)
