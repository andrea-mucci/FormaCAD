"""Trusted, editable Gen-34 plate programs for three solid modelling engines.

Only finite, normalized numeric literals enter the programs. Execute each in its
own new working directory. The caller owns isolation, limits and artifact checks.
"""

import math
from pathlib import Path
import sys

_FREECAD = Path(__file__).resolve().parents[1] / "scripts" / "freecad-python"

_CADQUERY = """import cadquery as cq

part = cq.Workplane("XY").box(width, length, thickness)
if diameter:
    part = part.faces(">Z").workplane().hole(diameter, depth=2 * thickness)
shape = part.val()
if not shape.isValid() or len(shape.Solids()) != 1:
    raise ValueError("invalid plate")
shape.exportStep("part.step")
if not shape.exportStl("part.stl", tolerance=0.01, angularTolerance=0.05, relative=False):
    raise RuntimeError("STL export failed")
"""

_OCCT = """from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer

origin = gp_Pnt(-width / 2, -length / 2, -thickness / 2)
shape = BRepPrimAPI_MakeBox(origin, width, length, thickness).Shape()
if diameter:
    axis = gp_Ax2(gp_Pnt(0, 0, -thickness), gp_Dir(0, 0, 1))
    cutter = BRepPrimAPI_MakeCylinder(axis, diameter / 2, 2 * thickness).Shape()
    cut = BRepAlgoAPI_Cut(shape, cutter)
    if not cut.IsDone():
        raise RuntimeError("cut failed")
    shape = cut.Shape()
if not BRepCheck_Analyzer(shape).IsValid():
    raise ValueError("invalid plate")
writer = STEPControl_Writer()
if writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone:
    raise RuntimeError("STEP transfer failed")
if writer.Write("part.step") != IFSelect_RetDone:
    raise RuntimeError("STEP export failed")
if not BRepMesh_IncrementalMesh(shape, 0.01, False, 0.05).IsDone():
    raise RuntimeError("tessellation failed")
stl = StlAPI_Writer()
stl.ASCIIMode = False
if not stl.Write(shape, "part.stl"):
    raise RuntimeError("STL export failed")
"""

_FREECAD_SOURCE = """from pathlib import Path
import FreeCAD as App
import Part
import MeshPart

doc = App.newDocument("Plate")
base = doc.addObject("Part::Box", "PlateBase")
base.Length, base.Width, base.Height = width, length, thickness
for axis, prop in zip("xyz", ("Length", "Width", "Height")):
    base.setExpression("Placement.Base." + axis, "-" + prop + " / 2")
part = base
if diameter:
    bore = doc.addObject("Part::Cylinder", "Bore")
    bore.Radius = diameter / 2
    bore.setExpression("Height", "2 * PlateBase.Height")
    bore.setExpression("Placement.Base.z", "-PlateBase.Height")
    part = doc.addObject("Part::Cut", "PlateCut")
    part.Base, part.Tool = base, bore
    base.Visibility = False
    bore.Visibility = False
doc.recompute()
shape = part.Shape
if shape.isNull() or not shape.isValid() or len(shape.Solids) != 1:
    raise ValueError("invalid plate")
doc.saveAs(str(Path.cwd() / "part.FCStd"))
shape.exportStep(str(Path.cwd() / "part.step"))
mesh = MeshPart.meshFromShape(Shape=shape, LinearDeflection=0.01,
                              AngularDeflection=0.05, Relative=False)
mesh.write(str(Path.cwd() / "part.stl"))
App.closeDocument(doc.Name)
"""

_PROGRAMS = {"cadquery": _CADQUERY, "occt": _OCCT, "freecad": _FREECAD_SOURCE}


def command(tool: str, spec: dict, work: Path) -> list[str]:
    """Write part.py and return argv. Run with cwd=work to collect its exports."""
    keys = ("width", "length", "thickness", "diameter")
    if tool not in _PROGRAMS or not work.is_absolute() or set(spec) != set(keys):
        raise ValueError("expected a supported solid backend, absolute work path and plate fields")
    if any(type(spec[k]) not in (int, float) for k in keys):
        raise ValueError("expected numeric plate dimensions")
    dims = [float(spec[k]) for k in keys]
    w, length, t, d = dims
    if not all(map(math.isfinite, dims)) or min(w, length, t) <= 0 or not 0 <= d < min(w, length):
        raise ValueError("expected positive dimensions and an optional interior bore")
    header = "# Editable plate dimensions in mm, centered at the origin.\n"
    header += "".join(f"{key} = {value!r}\n" for key, value in zip(keys, dims))
    script = work / "part.py"
    with script.open("x", encoding="utf-8") as stream:
        stream.write(header + "\n" + _PROGRAMS[tool])
    runtime = str(_FREECAD) if tool == "freecad" else sys.executable
    return [runtime, "-P" if tool == "freecad" else "-I", "-B", str(script)]
