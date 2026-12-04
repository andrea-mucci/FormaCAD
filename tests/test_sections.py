import ast
import json
from pathlib import Path
import tempfile
import unittest

import cadquery as cq

from cadbench import sections
from cadbench.fixtures import write_rows
from cadbench.phase1 import run
from cadbench.roundtrip import verify

PLATE = """import cadquery as cq
rise=2
depth=1.25
points=[(3,1),(2,rise),(1,1.5),(0,1)]
profile=cq.Workplane("XY").lineTo(4,0).lineTo(4,1).spline(points,includeCurrent=True).close()
result=profile.extrude(depth)
show_object(result)
"""
TRANSITION = """import cadquery as cq
rise=3
cap=1.5
result=(cq.Workplane("XY").circle(3).workplane(offset=rise).circle(2.5)
    .workplane(offset=rise/2).circle(cap).loft(ruled=True))
"""


def target(index, edit):
    h = edit.get("rise", 2 if index == 0 else 3)
    if index == 0:
        return (
            cq.Workplane("XY")
            .lineTo(4, 0)
            .lineTo(4, 1)
            .spline([(3, 1), (2, h), (1, 1.5), (0, 1)], includeCurrent=True)
            .close()
            .extrude(edit.get("depth", 1.25))
        ).val()
    cap = edit.get("cap", 1.5)
    # A ruled transition through coaxial circles is exactly two conical frusta.
    return cq.Solid.makeCone(3, 2.5, h).fuse(cq.Solid.makeCone(2.5, cap, h / 2, (0, 0, h)))


class SectionTests(unittest.TestCase):
    def test_negative_cases(self):
        for text in (
            PLATE.replace("True", "False"),
            PLATE.replace("includeCurrent=True", "includeCurrent=True,periodic=True"),
            PLATE.replace("rise=2", "rise=unknown(2)"),
            PLATE + "print(1)",
            PLATE.replace("rise=2\n", "") + "rise=2\n",
            TRANSITION.replace("rise=3", "rise=-3"),
            TRANSITION.replace("cap=1.5", "cap=0"),
            TRANSITION.replace("ruled=True", "combine='cut'"),
            TRANSITION.replace('"XY"', '"XZ"'),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                sections.extract(ast.parse(text))

    def test_independent_native_edits_and_reimport(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = []
            for i, (src, patches) in enumerate(
                [
                    (PLATE, [dict(rise=2.4), dict(depth=1.5)]),
                    (TRANSITION, [dict(rise=4), dict(cap=1.9)]),
                ]
            ):
                name = f"case{i}.py"
                (root / name).write_text(src)
                refs = []
                for j, patch in enumerate([{}, *patches]):
                    reference = target(i, patch)
                    refs.append(f"ref{i}-{j}.brep")
                    reference.exportBrep(str(root / refs[-1]))
                specs.append(
                    dict(
                        source=name,
                        reference=refs[0],
                        edits=[dict(set=p, reference=f) for p, f in zip(patches, refs[1:])],
                    )
                )
            write_rows(root / "manifest.jsonl", specs)
            report = run(specs, root, root / "converted", jobs=2, timeout=240)
            self.assertEqual(
                report["grades"], {"A": 2}, (root / "converted/records.jsonl").read_text()[-2500:]
            )
            for i in range(len(specs)):
                record = root / "converted" / f"{i:05d}" / "record.json"
                checks = json.loads(record.read_text())["checks"]
                bounds = [c for c in checks if c["status"] == "different_bounds"]
                self.assertTrue(bounds)
                self.assertTrue(all(c["expect_change"] and c["passed"] for c in bounds))
                for c in checks:
                    if not c["expect_change"]:
                        self.assertIsNotNone(c["relative_difference"])
            check = verify(root)
            self.assertEqual(check["comparisons_passed"], 12, check)
