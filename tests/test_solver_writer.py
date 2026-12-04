"""A cylinder whose sketch radius follows a named diameter after save and reopen."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from cadbench.phase1 import ROOT
from cadbench.solver_schema import compile_bindings


def cylinder():
    points = [(0, 0), (4, 0), (4, 10), (0, 10)]
    geometry = []
    constraints = []

    def add(kind, first, pos=0, second=-2000, end=0, value=0):
        constraints.append(
            dict(
                Type=kind,
                First=first,
                FirstPos=pos,
                Second=second,
                SecondPos=end,
                Third=-2000,
                ThirdPos=0,
                Value=value,
            )
        )

    for i, (x, y) in enumerate(points):
        j = (i + 1) % 4
        u, v = points[j]
        geometry.append(
            dict(
                kind="LineSegment",
                construction=False,
                values=dict(StartX=x, StartY=y, StartZ=0, EndX=u, EndY=v, EndZ=0),
            )
        )
        add(1, i, 2, j, 1)
        add(2 + i % 2, i)
    add(1, 0, 1, -1, 1)
    add(7, 0, 2, value=4)
    add(8, 1, 2, value=10)
    solver = dict(
        sketch="Sketch",
        geometry=geometry,
        constraints=constraints,
        source_reversed=False,
        bag=dict(name="Vars", label="Sizes", properties=dict(Diameter=dict(value=8, unit="mm"))),
        expressions=dict(Sketch=[dict(path="Constraints[9]", expression="Vars.Diameter / 2")]),
    )
    params, solver["bindings"], solver["units"] = compile_bindings(solver)
    return dict(node=dict(op="revolve", plane="XZ", angle=360, solver=solver), params=params)


class SolverWriter(unittest.TestCase):
    def test_native_edits_and_lost_driver(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cylinder.FCStd"
            result = subprocess.run(
                [ROOT / "scripts/freecad-python", "-", path, json.dumps(cylinder())],
                cwd=ROOT,
                timeout=60,
                capture_output=True,
                text=True,
                input="""
import json, math, sys
import FreeCAD as App
from cadbench.solver_writer import create, verify, solved_loops
job=json.loads(sys.argv[2])
doc=App.newDocument()
var=doc.addObject('App::VarSet','Dimensions')
for key,value in job['params'].items():
    name='Param_'+key
    var.addProperty('App::PropertyFloat',name)
    setattr(var,name,value)
obj=create(doc,**job)
assert math.isclose(obj.Shape.Volume,160*math.pi)
doc.saveAs(sys.argv[1])
App.closeDocument(doc.Name)
doc=App.openDocument(sys.argv[1])
doc.Dimensions.Param_Diameter=12
doc.Dimensions.Param_Sketch_C10=7
doc.recompute()
verify(doc,job['node'])
assert math.isclose(doc.Revolution.Shape.Volume,252*math.pi)
assert math.isclose(max(x for x,y in solved_loops(doc)[0]),6)
doc.Profile.setExpression('Constraints[9]', None)
doc.recompute()
try:
    verify(doc,job['node'])
except ValueError as exc:
    assert 'missing driving expression' in str(exc)
else:
    raise AssertionError('lost diameter driver accepted')
App.closeDocument(doc.Name)
""",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
