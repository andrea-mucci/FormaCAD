"""Small public examples independent of the evaluation panels."""

import json
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from formacad.fcl.intent import project
from formacad.fcl.pointer import convert_record
from formacad.fcl.session import Session
from formacad.fcl.spec import FIELDS, UNITS, Design, envelope
from formacad.fcl.verifier import Semantic

STOCK = "Plate with a centered round pocket"
DIMS = "; length 90 mm; width 40 mm; thickness 12 mm; pocket diameter 15 mm; pocket depth 8 mm"
PENDING = STOCK + DIMS.replace("; width 40 mm", "")
CHAIN = (
    "Make a rectangular plate with one centered circular blind pocket on the top face. "
    "Plate length 120 mm. Plate width 60 mm. Plate thickness 16 mm. "
    "Pocket diameter is half the plate width. Pocket depth is half the plate thickness."
)
GEARS = "; gear module 2 mm; driver teeth 23; driven teeth 33; face width 11 mm; common bore diameter 13 mm; common shaft diameter 12 mm; total backlash 0.22 mm"


class SemanticsTest(unittest.TestCase):
    def test_channels(self):
        self.assertEqual(len([v for v in UNITS.values() if v == "count"]), 5)
        self.assertEqual(UNITS["twist"], "deg")
        self.assertEqual(sum(map(len, FIELDS.values())), 47)
        raw = "plate length=90@2 width=40@3 thickness=12@4 pocket diameter=15@5 depth=8@6 end"
        pointers = "plate length=#1 width=#2 thickness=#3 pocket diameter=#4 depth=#5 end"
        self.assertEqual(convert_record(raw, STOCK + DIMS).state, "invalid")
        self.assertEqual(convert_record(pointers, STOCK + DIMS).state, "complete")

    def test_distinct_owners(self):
        for text in (
            "Round plate with a centered round pocket" + DIMS,
            "Plate with a central round pocket and a central round recess" + DIMS,
            "Two spur gears free on fixed shafts with the same tooth count" + GEARS,
            "Two spur gears on a common fixed shaft" + GEARS,
            "Two spur gears on the same shaft" + GEARS,
            "Keyed spindle with one hub and two bearings both at the same end; shaft diameter 30 mm; journal diameter 25 mm; hub outside diameter 60 mm; hub axial width 30 mm; square key size 8 mm; total clearance 0.1 mm",
        ):
            with self.subTest(text=text):
                self.assertEqual(Semantic().start(text, {}, {})["status"], "hold")

    def test_feature_scope(self):
        for f, text in (
            ("transmission", "Two keys on each shaft"),
            ("ornament", "Use ribs on the inside"),
            ("vase", "Put the flutes halfway up"),
            ("plate", "Cut at the bottom face"),
        ):
            with self.assertRaises(ValueError):
                project(f, text)
        p = project("transmission", "One keyed gear on each of two parallel shafts")
        self.assertIn(("gear.per_shaft", 1), p[1][0].requirements)
        p = project("vase", "Vary the wall thickness from 0.25 cm at the rim to 4 mm at the floor")
        self.assertEqual(p[2], {"lower": ("4", 1), "upper": ("2.5", 1)})

    def test_edit_proof(self):
        z = Semantic().start(CHAIN, {}, {})
        self.assertEqual(z["status"], "advisory", z)
        edge = next(e for e in z["coverage"]["edit_effects"] if e["field"] == "depth")
        self.assertEqual(
            (edge["driver"], edge["scale"], edge["sources"]), ("thickness", "1/2", [6, 4])
        )
        after = Design.parse(z["line"].replace("thickness=16", "thickness=18"))
        envelope(after)
        self.assertEqual(after.resolve()["depth"], 9)
        self.assertEqual(after.resolve()["diameter"], 30)
        self.assertFalse(z["approved"])

    def test_units_and_single_use(self):
        for reply, status in (
            ("3 cycles", "hold"),
            ("3 cm", "advisory"),
            ("3 cm and add a drain", "hold"),
        ):
            r = Semantic()
            q = r.start(PENDING, {}, {})
            self.assertEqual(q["status"], "ask", q)
            z = r.answer(q["key"], reply, {}, {})
            self.assertEqual(z["status"], status, reply)
            self.assertEqual(r.answer(q["key"], "3 cm", {}, {})["status"], "hold")

    def test_staged(self):
        s = Session()

        def send(**fields):
            return s.request(json.dumps(dict(revision="abc", **fields)))

        self.assertEqual(s.request('{"revision": "1","revision":"2"}')["status"], "hold")
        z = send(request="Create something unfamiliar")
        self.assertEqual(z["tasks"], ["audit"])
        self.assertEqual(send(token="stale", audit={})["status"], "hold")
        self.assertEqual(send(token=z["token"], audit={})["status"], "hold")
        with patch("formacad.fcl.session.validate", return_value=dict(status="hold")):
            self.assertEqual(send(request=CHAIN)["status"], "hold")

    def test_worker_timeout(self):
        def worker(*args, **kwargs):
            self.tmp = Path(kwargs["env"]["TMPDIR"])
            (self.tmp / "part.step").touch()
            raise subprocess.TimeoutExpired("worker", 240)

        with patch("formacad.fcl.session.subprocess.run", side_effect=worker):
            out = Session().request(json.dumps(dict(request=STOCK + DIMS, revision="x")))
            self.assertEqual(out["status"], "hold")
        self.assertFalse(self.tmp.exists())

    def test_real_plate(self):
        out = Session().request(json.dumps(dict(request=STOCK + DIMS, revision="x")))
        self.assertEqual(out["status"], "advisory", out)
        for stage in ("direct", "step"):
            self.assertAlmostEqual(out["geometry"]["result"][stage]["remaining_mm"], 4)
