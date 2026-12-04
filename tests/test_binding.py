from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from cadbench.binding import assemble, clauses, labels
from cadbench.author_study import gather, remap, select
from cadbench.cad_request import route
from cadbench.position import DEMO


class BindingTests(unittest.TestCase):
    def test_transitive_and_reordered(self):
        ops = [
            ("studs", 2, {"height": "@0"}),
            ("disk", 0, {"diameter": "@1", "thickness": "@2"}),
            ("xholes", 1, {}),
            ("bore", 0, {"diameter": "@3"}),
        ]
        tokens, links = assemble(ops)
        self.assertEqual(tokens, "disk @1 @2 bore @3 xholes @3 studs @3 @0".split())
        self.assertEqual(links[-2]["source"], "pair")
        with self.assertRaises(ValueError):
            assemble(ops[:-1])
        with self.assertRaises(ValueError):
            assemble(ops + ops)
        prompt = "Four studs matching the axis pair, height 3.4 mm. Disk diameter 80 mm and thickness 10 mm. Pair on X matching the center feature. Central hole diameter 5 mm."
        self.assertEqual(len(labels(dict(prompt=prompt, tokens=tokens, id="test"))), 4)
        self.assertEqual(clauses(prompt)[1][0], 3.4)

    def test_study_remaps_edits(self):
        r = dict(
            values=[80, 9, 4], tokens="disk @0 @1 bore @2 corners @2".split(), edits=[{"p2": 6}]
        )
        mapped = remap(
            r, "Hole diameter 4 mm. Disk thickness 9 mm and diameter 8 cm. Corner holes match."
        )
        self.assertEqual(mapped["tokens"], "disk @2 @1 bore @0 corners @0".split())
        self.assertEqual(mapped["edits"], [{"p0": 6}])
        with self.assertRaises(ValueError):
            remap(r, "Disk 80 mm thick 9 mm.")
        self.assertEqual(len(select()), 12)

    def test_consent_and_duplicate_rejection(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "input"
            r = dict(
                id="one",
                author_id="test",
                prompt="test fixture",
                human_authored=False,
                consent_local_evaluation=False,
            )
            path.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                gather([path], {"one"})
            r.update(human_authored=True, consent_local_evaluation=True)
            path.write_text(json.dumps(r))
            self.assertEqual(len(gather([path], {"one"})), 1)
            with self.assertRaises(ValueError):
                gather([path, path], {"one"})

    def test_routing(self):
        self.assertEqual(route(DEMO), "position")
        self.assertEqual(route("Four holes at quarter spans on X and Y"), "binding")
        self.assertEqual(route("Plate with countersunk holes"), "seat")
        self.assertEqual(route("Mirror holes from the left edge"), "relative")
