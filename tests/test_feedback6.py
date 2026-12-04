from copy import deepcopy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from cadbench import feedback6 as f, feedback6_data as data, feedback6_train as train

ROOT = f.ROOT / "results/gen6"


class GeometryFeedback(unittest.TestCase):
    def test_frozen_family_split_and_predictions(self):
        path = ROOT / "feedback6-data.jsonl"
        report = json.loads((ROOT / "feedback6.json").read_text())
        self.assertEqual(report["data_sha256"], sha256(path.read_bytes()).hexdigest())
        self.assertEqual(report["weights_sha256"], sha256(f.WEIGHTS.read_bytes()).hexdigest())
        rows, held = train.load_data(path)
        self.assertEqual(train.counts(rows), report["train"])
        self.assertEqual(train.counts(held), report["grid_test"])

        def axes(items):
            return {
                tuple(sorted(k for k in r["request"]["parameters"] if k.startswith("pitch_")))
                for r, _, _ in items
            }

        self.assertEqual(axes(rows), {("pitch_x",), ("pitch_y",)})
        self.assertEqual(axes(held), {("pitch_x", "pitch_y")})
        discoveries = 0
        for row, features, y in held:
            values = f.risks(f.load(), features)
            top = max(range(len(values)), key=values.__getitem__)
            self.assertEqual(top, report["rows"][row["index"]]["methods"]["learned"]["trial"])
            discoveries += y[top]
        self.assertEqual(discoveries, report["methods"]["learned"]["discovered"])

    def test_reference_feedback_is_measured_before_compiler(self):
        r = data.design(0, True)
        a = f.review(r)
        self.assertFalse(a["check"]["ok"])
        self.assertEqual(a["check"]["stage"], "OCCT reference")
        self.assertEqual(data.outcome(r, a["tested"]), "volume_or_topology")
        self.assertEqual(data.outcome(r, {}), "pass")
        b = f.review(data.design(1, True))
        self.assertTrue(b["check"]["ok"])
        self.assertGreater(b["check"]["volume_mm3"], 0)

    def test_optional_check_preserves_choice_and_avoids_duplicate_rebuild(self):
        r = data.design(0, True)
        proposal = dict(
            request=r,
            questions=["Which pitch?"],
            clarification={"required": True},
            candidates=[dict(id=1, request=deepcopy(r)), dict(id=2, request=data.design(1, True))],
            selection={"selected": 1},
        )
        saved = deepcopy(proposal)
        with patch.object(f, "verify", return_value={"ok": False}) as verify:
            result = f.apply(proposal)
            self.assertEqual(verify.call_count, 2)
        self.assertEqual(proposal, saved)
        for key in ("request", "questions", "clarification", "selection"):
            self.assertEqual(result[key], saved[key])
        self.assertEqual([c["id"] for c in result["candidates"]], [1, 2])
        self.assertEqual(result["feedback"], result["candidates"][0]["feedback"])
        self.assertEqual(
            result["feedback"]["tested"], result["feedback"]["ranked_edits"][0]["edit"]
        )

    def test_unsupported_and_out_of_range(self):
        r = data.design(1, True)
        r["features"][0]["mirror"] = "both"
        a = dict(request=r)
        self.assertEqual(f.apply(a), a)
        r = data.design(1, True)
        r["parameters"]["pitch_x"] = 900
        with patch.object(f, "verify", return_value={"ok": False}):
            report = f.review(r)
        self.assertTrue(
            any(abs(item["edit"].get("pitch_x", 0)) > 1000 for item in report["skipped"])
        )


if __name__ == "__main__":
    unittest.main()
