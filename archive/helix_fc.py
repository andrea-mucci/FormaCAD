"""Live native sweep. Match the source spine approximation in a separate OCCT runtime."""

import math
import os
from pathlib import Path
import subprocess
import tempfile

import FreeCAD as App
import Part
from cadbench.helix import dimensions, resolve, KEYS
from cadbench.sweeps_fc import sketch, segments


class Spine:
    """Only dimensions cross the runtime boundary. No command or file comes from the document."""

    def dumps(self):
        return None

    def loads(self, state):
        pass

    def execute(self, obj):
        values = [getattr(obj, k.title()).Value for k in KEYS]
        dimensions(*values)
        root = Path(__file__).resolve().parents[1]
        py = Path(os.environ.get("CADBENCH_PYTHON", root / ".venv/bin/python"))
        if not py.is_absolute() or not py.is_file():
            raise ValueError("Set CADBENCH_PYTHON to the absolute project Python executable")
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "LANG", "TMPDIR"}}
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "wire.brep"
            subprocess.run(
                [
                    str(py),
                    "-I",
                    str(root / "cadbench/spine_worker.py"),
                    *map(str, values),
                    str(file),
                ],
                env=env,
                cwd=tmp,
                timeout=60,
                check=True,
            )
            shape = Part.read(str(file))
            if not shape.isValid() or len(shape.Edges) != 1:
                raise ValueError("invalid helical spine")
            obj.Shape = shape


def create(doc, node, params, scalar):
    resolve(node, params)
    path = doc.addObject("Part::FeaturePython", "HelicalSpine")
    for k in KEYS:
        path.addProperty("App::PropertyLength", k.title(), "Helix")
        path.setExpression(k.title(), scalar(node[k], params)[0])
    path.Proxy = Spine()
    path.Visibility = False
    sk = sketch(doc, "Section", "XZ")
    pts = [[f"({x})+({y})" for x, y in zip(node["center"], pt)] for pt in node["points"]]
    segments(sk, [*pts, pts[0]], params, scalar)
    doc.recompute()
    obj = doc.addObject("Part::Sweep", "Sweep")
    obj.Spine = (path, [])
    obj.Sections = [sk]
    obj.Frenet = True
    obj.Transition = "Right corner"
    obj.Solid = True
    obj.Linearize = False
    doc.recompute()
    return obj


def verify(doc, node, params, scalar):
    n = resolve(node, params)
    path = doc.HelicalSpine
    if not isinstance(path.Proxy, Spine) or not doc.Section.FullyConstrained:
        raise ValueError("missing live helix proxy or unconstrained section")
    for k in KEYS:
        if not math.isclose(getattr(path, k.title()).Value, n[k], abs_tol=1e-8):
            raise ValueError("stale helix dimension")
    (edge,) = path.Shape.Edges
    for t in (0, 0.25, 0.5, 0.75, 1):
        z = t * n["height"]
        angle = 2 * math.pi * z / n["pitch"]
        target = App.Vector(n["radius"] * math.cos(angle), n["radius"] * math.sin(angle), z)
        actual = edge.valueAt(edge.FirstParameter + t * (edge.LastParameter - edge.FirstParameter))
        if (actual - target).Length > 1e-5:
            raise ValueError("wrong helix phase or pitch")
