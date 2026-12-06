import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from cadbench import channel42 as c


class PassageTests(unittest.TestCase):
    def test_twist_maps_top_to_correct_terminal(self):
        # At 1.2 rad with three bores the closest lower center belongs to a different bore.
        r = dict(c.audit.organic28.design(2), through=1, twist=1.2, aspect=1.0)
        channels = c.trace(c.audit.multi29_step.build(r))
        self.assertEqual([p["end"] for p in channels].count("bottom"), 1)
        outlet = next(p for p in channels if p["end"] == "bottom")
        self.assertGreater(outlet["top"]["y"], 0)
        self.assertAlmostEqual(outlet["terminal"]["x"], 0.4 * r["radius_mm"], places=4)
        self.assertAlmostEqual(outlet["terminal"]["y"], 0, places=4)
        for p in channels:
            if p["end"] == "floor":
                self.assertAlmostEqual(
                    p["terminal"]["z"], r["floor_fraction"] * r["height_mm"], places=4
                )

    def test_crossed_endpoints_and_ambiguity(self):
        channels = [dict(top=dict(x=x), end="bottom", terminal=dict(x=-x)) for x in (-1, 1)]
        spec = c.reference(channels, 0.125, 0.125)
        self.assertEqual(c.decide(channels, spec)["observed_by_request"], [1, 0])
        self.assertEqual(c.decide(channels, dict(spec, guard_mm=0.126))["status"], "inside_guard")
        self.assertEqual(c.decide(channels[:1], spec)["status"], "wrong_count")
        a, b = spec["channels"]
        a["terminal"], b["terminal"] = b["terminal"], a["terminal"]
        self.assertEqual(c.decide(channels, spec)["status"], "outside_limits")
        self.assertEqual(c.decide(channels, c.reference(channels, 3))["status"], "ambiguous")
        for g in (True, -1, float("nan")):
            with self.assertRaises(ValueError):
                c.decide(channels, dict(spec, guard_mm=g))

    def test_independent_cylindrical_step_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            step, spec, out = [Path(tmp) / k for k in ("a.step", "spec.json", "result.json")]
            part = cq.Workplane("XY").circle(20).extrude(30).faces(">Z").workplane().hole(6, 12)
            part.val().exportStep(str(step))
            row = dict(top=dict(width_x=[5.99, 6.01]), end="floor", terminal=dict(z=[17.99, 18.01]))
            spec.write_text(json.dumps(dict(guard_mm=0.002, channels=[row])))
            self.assertEqual(c.run(step, spec, out), "within_limits")
            self.assertTrue(json.loads(out.read_text())["review_required"])
            with self.assertRaises(FileExistsError):
                c.run(step, spec, out)
            spec.write_text('{"guard_mm":0,"guard_mm":1}')
            with self.assertRaises(ValueError):
                c.run(step, spec, out)
