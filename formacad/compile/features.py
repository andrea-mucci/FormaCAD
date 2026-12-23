"""Ordered feature graphs with stable semantic face and tool references."""

from dataclasses import dataclass

import cadquery as cq

from formacad.fdl.expr import number, resolve
from formacad.fdl.schema import Failure

from .gears import Gear
from .stdparts import boolean, standard

XYZ = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
PLANES = ("XY", "XZ", "YZ")
ORIGIN = (0, 0, 0)

# Reject ignored arguments (particularly typos in optional inputs).
FIELDS = {
    "extrude": "sketch distance mode",
    "revolve": "sketch axis angle mode",
    "loft": "sketches ruled mode inner",
    "sweep": "sketch path mode",
    "gear": "module teeth face bore backlash key key_depth",
    "linear_pattern": "count source step",
    "circular_pattern": "count source angle",
    "mirror": "source plane",
    "hole": "diameter depth center face",
    "fillet": "radius face",
    "chamfer": "distance face",
    "shell": "thickness face",
    "boolean": "tool mode",
}
SKETCH = {
    "rectangle": "width height",
    "circle": "diameter",
    "slot": "length width",
    "polygon": "points",
    "line": "points closed",
    "arc": "points closed",
    "spline": "points closed",
}
CATALOG = {"bearing": "size", "screw": "size length", "key": "width height length"}


def arguments(f):
    op = f["op"]
    if op == "sketch":
        keys = "kind plane center offset " + SKETCH[f["kind"]]
    elif op == "stdpart":
        keys = "kind " + CATALOG[f["kind"]]
    elif op == "code":
        raise ValueError("code features disabled")
    else:
        keys = FIELDS[op]
    extra = f.keys() - {"id", "op"} - set(keys.split())
    if extra:
        raise ValueError(f"unrecognized {op} argument {min(extra)}")
    for option in ("closed", "ruled"):
        if option in f and type(f[option]) is not bool:
            raise ValueError(f"{option} must be Boolean")


def count(n, values):
    n = number(n, values, "1")
    if n != int(n) or not 1 <= n <= 512:
        raise ValueError("expected an integer from 1 to 512")
    return int(n)


def cardinal(shape, name, reference=None):
    """Match one surviving planar end by orientation and signed station."""
    direction = {"top": 1, "bottom": -1}[name]
    origin = reference if reference is not None else shape
    box = origin.BoundingBox()
    z = box.zmax if direction == 1 else box.zmin
    hits = [
        f
        for f in shape.Faces()
        if f.geomType() == "PLANE"
        and f.normalAt().z * direction > 1 - 1e-10
        and abs(f.Center().z - z) < 1e-5
    ]
    if len(hits) != 1:
        raise ValueError(f"expected exactly one {name} face at z={z:g}")
    return hits[0]


@dataclass
class Sketch:
    wire: cq.Wire
    normal: cq.Vector
    kind: str

    def profile(self):
        if not self.wire.IsClosed() or not cq.Face.makeFromWires(self.wire).isValid():
            raise ValueError("close the sketch with a single simple boundary")
        return self.wire


class Part:
    def __init__(self, item, values):
        self.values = values
        self.name = item["id"]
        self.at = self.vector(item.get("at", ORIGIN))
        self.anchored = "at" in item
        self.body = None
        self.features, self.sketches, self.tools, self.states, self.gears = {}, {}, {}, {}, {}
        self.instances = 0
        for f in item["features"]:
            name = f.get("id")
            try:
                if not isinstance(name, str) or not name or "." in name or name in self.features:
                    raise ValueError("provide a unique feature name without dots")
                arguments(f)
                self.features[name] = f
                self.apply(f)
            except Exception as exc:
                hint = str(exc) if isinstance(exc, ValueError) else "check profile and dimensions"
                if isinstance(exc, KeyError):
                    hint = f"missing or unsupported argument or reference {exc}"
                raise Failure(
                    "geometry",
                    f"{self.name}.{name}",
                    f"valid {f.get('op')}",
                    type(exc).__name__,
                    hint[:180],
                ) from exc
        if self.body is None:
            raise ValueError("part needs a solid feature")

    def mm(self, value):
        x = number(value, self.values)
        if abs(x) > 1e7:
            raise ValueError("coordinate outside modeling precision")
        return x

    def length(self, value):
        n = self.mm(value)
        if n <= 1e-6:
            raise ValueError("dimension must be positive above kernel tolerance")
        return n

    def vector(self, row, n=3):
        if not isinstance(row, (tuple, list)) or len(row) != n:
            raise ValueError(f"expected {n} coordinates")
        return tuple(self.mm(v) for v in row)

    def sketch(self, f):
        plane = f.get("plane", "XY")
        if plane not in PLANES:
            raise ValueError("sketch plane must be XY, XZ or YZ")
        axis = cq.Plane.named(plane)
        u, v = self.vector(f.get("center", (0, 0)), 2)
        origin = axis.toWorldCoords((u, v, self.mm(f.get("offset", 0))))
        wp = cq.Workplane(plane, origin=origin)
        kind = f["kind"]
        if kind == "rectangle":
            wire = wp.rect(self.length(f["width"]), self.length(f["height"])).val()
        elif kind == "circle":
            wire = cq.Wire.makeCircle(self.length(f["diameter"]) / 2, origin, axis.zDir)
        elif kind == "slot":
            size, width = self.length(f["length"]), self.length(f["width"])
            if size <= width:
                raise ValueError("slot length must exceed width")
            wire = wp.slot2D(size, width).val()
        else:
            if not 2 <= len(f["points"]) <= 256:
                raise ValueError("use 2 to 256 points")
            points = [wp.plane.toWorldCoords(self.vector(p, 2)) for p in f["points"]]
            closed = f.get("closed", False)
            if kind in {"line", "polygon"}:
                wire = cq.Wire.makePolygon(points, close=kind == "polygon" or closed)
            elif kind == "arc":
                if len(points) != 3:
                    raise ValueError("use start, intermediate and end for an arc")
                edges = [cq.Edge.makeThreePointArc(*points)]
                if closed:
                    edges.append(cq.Edge.makeLine(points[-1], points[0]))
                wire = cq.Wire.assembleEdges(edges)
            else:
                wire = cq.Wire.assembleEdges([cq.Edge.makeSpline(points, periodic=closed)])
        if not wire.isValid():
            raise ValueError("invalid wire")
        return Sketch(wire, axis.zDir, kind)

    def face(self, f):
        base, _, meaning = f.get("face", "top").rpartition(".")
        return cardinal(self.body, meaning, self.states[base] if base else None)

    def solid(self, f):
        op = f["op"]
        if op == "gear":
            gear = Gear(
                self.length(f["module"]),
                count(f["teeth"], self.values),
                self.length(f["face"]),
                self.mm(f["bore"]),
                self.mm(f["backlash"]),
                self.mm(f.get("key", 0)),
                self.mm(f.get("key_depth", 0)),
            )
            self.gears[f["id"]] = gear
            return gear.shape()
        if op == "stdpart":
            return standard(f, self.length)
        if op == "loft":
            if not 2 <= len(f["sketches"]) <= 32:
                raise ValueError("loft requires 2 to 32 ordered profiles")
            profiles = [self.sketches[s].profile() for s in f["sketches"]]
            ruled = f.get("ruled", False)
            if "inner" in f:
                if not 2 <= len(f["inner"]) <= 32:
                    raise ValueError("use 2 to 32 ordered cavity profiles")
                inner = [self.sketches[s].profile() for s in f["inner"]]
                return vessel(profiles, inner, ruled)
            return cq.Solid.makeLoft(profiles, ruled=ruled)
        sketch = self.sketches[f["sketch"]]
        wire = sketch.profile()
        if op == "extrude":
            distance = self.mm(f["distance"])
            if abs(distance) < 1e-6:
                raise ValueError("extrusion has no thickness")
            return cq.Solid.extrudeLinear(wire, [], sketch.normal * distance)
        if op == "sweep":
            path = self.sketches[f["path"]].wire
            if path.IsClosed():
                raise ValueError("provide an open sweep path")
            return cq.Solid.sweep(wire, [], path)
        if op == "revolve":
            angle = number(f.get("angle", 360), self.values, "deg")
            if not 0 < angle <= 360:
                raise ValueError("angle must lie in (0,360]")
            return cq.Solid.revolve(wire, [], angle, ORIGIN, XYZ[f.get("axis", "Z")])
        raise ValueError("unsupported operation")

    def cutter(self, f):
        face = self.face(f)
        x, y = self.vector(f.get("center", (0, 0)), 2)
        depth = self.length(f["depth"]) if "depth" in f else self.body.BoundingBox().zlen + 1
        radius = self.length(f["diameter"]) / 2
        return cq.Solid.makeCylinder(radius, depth, (x, y, face.Center().z), -face.normalAt())

    def copies(self, f):
        tool, mode = self.tools[f["source"]]
        if mode == "new":
            raise ValueError("use a Boolean to apply a separate tool")
        if f["op"] == "mirror":
            if f["plane"] not in PLANES:
                raise ValueError("mirror plane must be XY, XZ or YZ")
            yield tool.mirror(f["plane"]), mode
            return
        n = count(f["count"], self.values)
        if n < 2:
            raise ValueError("pattern needs at least two instances")
        if f["op"] == "linear_pattern":
            delta = cq.Vector(self.vector(f["step"]))
            for i in range(1, n):
                yield tool.translate(delta * i), mode
        else:
            angle = number(f.get("angle", 360 / n), self.values, "deg")
            if abs(angle) > 360:
                raise ValueError("pattern step exceeds one turn")
            for i in range(1, n):
                yield tool.rotate(ORIGIN, XYZ["Z"], angle * i), mode

    def merge(self, tool, mode):
        self.instances += 1
        if self.instances > 512:
            raise ValueError("part exceeds the 512 instance budget")
        if not tool.isValid() or not tool.Solids():
            raise ValueError("invalid solid")
        if self.body is None:
            if mode not in ("new", "add"):
                raise ValueError("first solid must be additive")
            self.body = tool
        elif mode != "new":
            result = boolean(self.body, tool, mode)
            if not result.Solids() or abs(result.Volume() - self.body.Volume()) < 1e-9:
                raise ValueError("empty result or Boolean had no effect")
            self.body = result

    def apply(self, f):
        op, name = f["op"], f["id"]
        if op == "sketch":
            self.sketches[name] = self.sketch(f)
            return
        if op in ("shell", "chamfer", "fillet"):
            face = self.face(f)
            (solid,) = self.body.Solids()
            if op == "shell":
                self.body = solid.hollow([face], -self.length(f["thickness"]), kind="intersection")
            elif op == "chamfer":
                self.body = solid.chamfer(self.length(f["distance"]), None, face.Edges())
            else:
                self.body = solid.fillet(self.length(f["radius"]), face.Edges())
        elif op in ("linear_pattern", "circular_pattern", "mirror"):
            for tool, mode in self.copies(f):
                self.merge(tool, mode)
        else:
            mode = f.get("mode", "add")
            if op == "hole":
                tool, mode = self.cutter(f), "cut"
            elif op == "boolean":
                tool = self.tools[f["tool"]][0]
                if mode not in ("add", "cut", "intersect"):
                    raise ValueError("invalid Boolean mode")
            else:
                tool = self.solid(f)
            separate = mode == "new" and self.body is not None
            self.merge(tool, mode)
            self.tools[name] = (tool, mode if separate or mode != "new" else "add")
            if separate:
                return
        if not self.body.isValid() or self.body.Volume() <= 0:
            raise ValueError("invalid topology or nonpositive volume")
        self.states[name] = self.body


def vessel(outer, inner, ruled):
    """Sew two loft skins to a floor, foot and annular rim.

    Generalizes the prior open-vessel kernel from prescribed surface functions
    to user-supplied profiles. A common rim plane and nonzero floor are required.
    """
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Check

    def skin(wires):
        builder = BRepOffsetAPI_ThruSections(False, ruled)
        station = -float("inf")
        for wire in wires:
            box = wire.BoundingBox()
            if box.zlen > 1e-5 or box.zmin <= station:
                raise ValueError("loft profiles must ascend along Z")
            station = box.zmax
            builder.AddWire(wire.wrapped)
        builder.Build()
        if not builder.IsDone():
            raise ValueError("failed loft skin")
        return cq.Shape.cast(builder.Shape()).Faces()

    foot, mouth = outer[0], outer[-1]
    floor, lip = inner[0], inner[-1]
    if floor.Center().z <= foot.Center().z or abs(mouth.Center().z - lip.Center().z) > 1e-6:
        raise ValueError("check floor thickness and matching rim Z")
    faces = [
        *skin(outer),
        *skin(inner),
        cq.Face.makeFromWires(mouth, [lip]),
        cq.Face.makeFromWires(foot),
        cq.Face.makeFromWires(floor),
    ]
    shell = cq.Shell.makeShell(faces)
    if not shell.Closed():
        raise ValueError("open loft shell")
    solid = cq.Solid.makeSolid(shell)
    if not solid.isValid() or not BRepAlgoAPI_Check(solid.wrapped).IsValid():
        raise ValueError("invalid or intersecting loft")
    return solid


def compile_parts(doc):
    parts = {}
    try:
        values = resolve(doc["params"])
        for item in doc["parts"]:
            name = item["id"]
            if not isinstance(name, str) or not name or name in parts:
                raise ValueError("use a unique nonempty part id")
            if set(item) - {"id", "features", "at"}:
                raise ValueError("parts accept only id, features and at")
            parts[name] = Part(item, values)
        if not parts:
            raise ValueError("provide at least one part")
        return parts
    except Failure:
        raise
    except Exception as exc:
        raise Failure("parts", "build", "valid part graph", type(exc).__name__, str(exc)) from exc
