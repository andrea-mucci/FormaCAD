import json
from pathlib import Path
import tempfile
import unittest

from cadbench import affine, cad_request, chat16, curve16, dialog16 as d, gen16

PLATE = (Path(__file__).resolve().parents[1] / "examples/gen15.txt").read_text()


def start(text):
    return d.start(cad_request.propose(text, "gen16"))


class Conversation(unittest.TestCase):
    def test_simulation_cannot_export_even_without_pending_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "export"
            with self.assertRaisesRegex(ValueError, "confirm the original proposal"):
                cad_request.export_reviewed({"simulation": True, "pending": []}, out, [])
            self.assertFalse(out.exists())

    def test_profile_changes_links_and_focus(self):
        s = start(curve16.EXAMPLE)
        s = d.turn(s, "use a flat bridge with shoulder radius 13 mm")
        s = d.turn(s, "increase it by 1 mm")
        s = d.turn(s, "link base thickness to half wall plus 3 mm")
        s = d.turn(s, "increase wall by 2 mm")
        self.assertEqual(s["history"][-1]["changed_mm"], {"base": 6, "wall": 6})
        self.assertEqual(d.reviewed(s)["parameters"]["radius"], 14)
        semicircle = d.turn(s, "use a semicircular crown")
        self.assertNotIn("radius", d.reviewed(semicircle)["parameters"])
        self.assertEqual(d.reviewed(d.turn(semicircle, "undo")), d.reviewed(s))
        self.assertEqual(d.replay(s), s)

    def test_atomic_edit_and_rejected_turn(self):
        s = start(curve16.EXAMPLE)
        bad = d.turn(s, "set span to 9 cm")
        self.assertEqual(bad["status"], "refused")
        self.assertEqual(s["current"], bad["current"])
        with self.assertRaises(ValueError):
            d.reviewed(bad)
        ok = d.turn(bad, "set span to 9 cm and set rise to 7 cm")
        self.assertEqual(d.reviewed(ok)["parameters"]["span"], 90)
        restored = d.turn(ok, "undo")
        self.assertEqual(d.reviewed(restored), d.reviewed(s))
        self.assertEqual(d.reviewed(d.turn(restored, "redo")), d.reviewed(ok))
        branch = d.turn(restored, "increase rise by 2 mm")
        self.assertEqual(d.turn(branch, "redo")["status"], "refused")

    def test_choice_then_ambiguous_and_linked_edits(self):
        s = start(PLATE)
        with self.assertRaises(ValueError):
            d.reviewed(s)
        for _ in range(2):
            key = d.choices(s)[0]["key"]
            s = d.turn(s, {"f3_y": "follow the first hole", "f2_diameter": "yes"}[key])
        self.assertFalse(d.question(s))
        s = d.turn(s, "move the first hole up by 3 mm")
        self.assertEqual(s["history"][-1]["changed_mm"], {"f1_y": -13, "f3_y": -13})
        asked = d.turn(s, "increase diameter by 1 mm")
        self.assertEqual(asked["status"], "ask")
        self.assertEqual(d.reviewed(d.turn(asked, "cancel")), d.reviewed(s))
        failed = d.turn(asked, "third hole")
        self.assertEqual(failed["pending"], asked["pending"])
        s = d.turn(failed, "first hole")
        self.assertEqual(affine.expand_parameters(d.reviewed(s))["f2_diameter"], 7)
        s = d.turn(s, "unlink f2_diameter and set it to 8 mm")
        self.assertEqual(d.reviewed(s)["parameters"]["f2_diameter"], 8)

    def test_suggestions_require_review(self):
        a = gen16.load().inspect(PLATE)
        draft = gen16.hypothesis(a)
        self.assertTrue(draft["pending"])
        s = d.turn(d.start(a), "apply suggestions")
        self.assertEqual(d.reviewed(s), draft["request"])
        self.assertTrue(d.question(d.turn(s, "undo")))
        confirm = start(PLATE.replace("width = 14 mm", "height = 14 mm"))
        self.assertTrue(d.question(d.turn(confirm, "apply suggestions")))

    def test_persistence_and_review(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            s = d.turn(start(curve16.EXAMPLE), "increase rise by 2 mm")
            chat16.save(s, p / "s")
            self.assertEqual(chat16.load(p / "s"), s)
            self.assertIn("<svg", chat16.review(s, p / "review").read_text())
            with self.assertRaises(FileExistsError):
                chat16.save(s, p / "s")
            record = json.loads((p / "s").read_text())
            record["history"][0]["text"] = "increase rise by 4 mm"
            (p / "s").write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                chat16.load(p / "s")
