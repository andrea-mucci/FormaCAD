from pathlib import Path
import runpy
import tempfile
import unittest
from xml.etree import ElementTree

from cadbench import curve16 as c, curve16_eval, design


class Arch(unittest.TestCase):
    def test_reordered_units_and_analytic_interfaces(self):
        q = c.predict(
            "Build an arched bracket with inside height 4 cm, foot thickness 5 mm, "
            "rib width 1.6 cm, bore diameter 6 mm, wall 4 mm, foot 18 mm and span 48 mm."
        )
        self.assertEqual(q, c.predict(c.EXAMPLE))
        m = c.validate(q | dict(edits=[dict(span=50)]))
        self.assertEqual(
            (m["inner_radius_mm"], m["spring_height_mm"], m["mounting_pitch_mm"]), (24, 16, 74)
        )
        self.assertEqual(m["edited"][0]["inner_radius_mm"], 25)
        self.assertEqual(m["edited"][0]["mounting_pitch_mm"], 76)
        self.assertAlmostEqual(m["volume_mm3"], 9872.86683675)

    def test_bridge_radius_preserves_mounts(self):
        q = c.predict(c.EXAMPLE + ", shoulder radius 14 mm")
        m = c.validate(q | dict(edits=[dict(radius=9)]))
        e = m["edited"][0]
        self.assertEqual((m["bridge_mm"], e["bridge_mm"]), (20, 30))
        self.assertEqual(m["mounting_pitch_mm"], e["mounting_pitch_mm"])
        self.assertNotAlmostEqual(m["volume_mm3"], e["volume_mm3"])
        html = c.review_html(q)
        ElementTree.fromstring("<svg" + html.split("<svg", 1)[1].split("</svg>", 1)[0] + "</svg>")
        self.assertIn("radius", html)
        self.assertNotIn("<script", html)

    def test_reject_ambiguous_or_invalid_dimensions(self):
        for prompt in [
            c.EXAMPLE + ", wall 2 mm",
            c.EXAMPLE.replace("6 mm", "6"),
            c.EXAMPLE + ", radius 24 mm",
            c.EXAMPLE + ", round the edges",
            c.EXAMPLE.replace("rise 40", "rise 26"),
            c.EXAMPLE.replace("bore 6", "bore 16"),
        ]:
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                c.predict(prompt)
        for patch in [dict(bore=19), dict(span=-4), dict(unused=2), dict(foot=True)]:
            with self.assertRaises(ValueError):
                c.validate(c.predict(c.EXAMPLE) | dict(edits=[patch]))

    def test_reopened_semicircle_and_linked_bridge(self):
        cases = list(curve16_eval.cases())
        for index, edit in [(0, dict(span=53)), (3, dict(radius=12, wall=5))]:
            _, q = cases[index]
            q["edits"] = [edit]
            with self.subTest(index=index), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "native"
                result = c.export(q, out)
                self.assertTrue(result["ok"])
                self.assertEqual(len(result["checks"]), 2)
                self.assertTrue((out / "part.FCStd").is_file())
                # Only run the source this test generated from fixed synthetic inputs.
                program = runpy.run_path(str(out / "part.py"))
                actual = program["make"](q["parameters"] | edit)
                self.assertTrue(design.compare_shapes(actual, c.build(c.states(q)[1]))["ok"])
                self.assertFalse(design.compare_shapes(actual, program["result"])["ok"])
                with self.assertRaises(FileExistsError):
                    c.export(q, out)
                if index == 3:
                    with self.assertRaises(ValueError):
                        c.states(q | dict(edits=[dict(base=7)]))
                    with self.assertRaises(ValueError):
                        program["make"](q["parameters"] | dict(base=7))


if __name__ == "__main__":
    unittest.main()
