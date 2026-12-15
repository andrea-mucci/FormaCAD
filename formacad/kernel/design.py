"""Parametric draft compiler for the closed text-to-CAD grammar.

Dimensions in mm, angles in degrees. Parts share an XY centre and a vertical
axis. The program is the only editable input. Links are regenerated from a
fixed dependency graph on every edit, including when opening a saved program.
No expressions, paths or executable source are accepted from the decoder.
"""

from itertools import product
import math
import operator

import cadquery as cq

from formacad.data.design_schema import Program
from formacad.kernel import program as machining
from formacad.kernel.axial_program import require


# Geometry limits for this compiler, not manufacturing tolerances.
_WEB = 0.5
_LIMITS = {
    "ribs": (4, 24),
    "drains": (2, 20),
    "clearance": (0.05, 12),
    "tolerance": (0.001, 2),
    "height": (2, 300),
}


def _links(program):
    """Emit the same typed, topologically sorted dependencies consumed by build."""
    result = []
    values = dict(program.values)
    operators = {
        "add": operator.add,
        "subtract": operator.sub,
        "multiply": operator.mul,
        "divide": operator.truediv,
        "copy": operator.pos,
    }

    def link(name, op, *args, unit="mm"):
        value = operators[op](*(values[a] if isinstance(a, str) else a for a in args))
        values[name] = value
        result.append(dict(name=name, op=op, args=list(args), value=value, unit=unit))

    ops = program.ops
    if "plate" in ops:
        if "drill" in ops:
            for axis, key in (("x", "length"), ("y", "width")):
                link(f"plate.half_{axis}", "divide", key, 2)
                link(f"drill.offset_{axis}", "subtract", f"plate.half_{axis}", "inset")
            link("drill.through", "copy", "thickness")
        if "pocket" in ops:
            link("pocket.floor", "subtract", "thickness", "depth")
    elif "ring" in ops:
        link("ring.outer_diameter", "copy", "diameter")
        link("seat.height", "copy", "height")
        link("seat.inner_diameter", "add", "ring.outer_diameter", "clearance")
        link("seat.wall_allowance", "multiply", "wall", 2)
        link("seat.outer_diameter", "add", "seat.inner_diameter", "seat.wall_allowance")
        link("fit.nominal_diametral", "copy", "clearance")
        link("fit.nominal_radial", "divide", "clearance", 2)
        link("fit.stack", "multiply", "tolerance", 2)
        link("fit.min_diametral", "subtract", "clearance", "fit.stack")
        link("fit.max_diametral", "add", "clearance", "fit.stack")
    else:
        link("planter.radius", "divide", "diameter", 2)
        link("planter.inner_radius", "subtract", "planter.radius", "wall")
        link("planter.relief", "copy", 2 if "spiral" in ops else 0)
        link("planter.envelope_radius", "add", "planter.radius", "planter.relief")
        if "spiral" in ops:
            link("spiral.pitch_angle", "divide", 360, "ribs", unit="deg")
            link("spiral.height", "copy", "height")
        if "drain" in ops:
            link("drain.radius", "divide", "diameter", 4)
            link("drain.pitch_angle", "divide", 360, "drains", unit="deg")
            link("drain.through", "copy", "floor")
        if "saucer" in ops:
            link("saucer.nominal_radial", "copy", "clearance")
            link("saucer.inner_radius", "add", "planter.envelope_radius", "saucer.nominal_radial")
            link("saucer.outer_radius", "add", "saucer.inner_radius", "wall")
            link("saucer.lip_z", "copy", 12)
            link("saucer.bottom_z", "multiply", "floor", -1)
            link("saucer.height", "subtract", "saucer.lip_z", "saucer.bottom_z")
    return result


def _resolve(program):
    require(isinstance(program, Program), "expected an editable program")
    for key, value in program.values.items():
        if key == "twist":
            require(5 <= abs(value) <= 180, "twist must have magnitude 5 to 180 degrees")
        else:
            lo, hi = _LIMITS.get(key, (_WEB, 500))
            require(lo <= value <= hi, f"{key} outside supported range")
    links = _links(program)
    v = {**program.values, **{node["name"]: node["value"] for node in links}}
    ops = program.ops
    if "plate" in ops:
        if "pocket" in ops:
            require(v["pocket.floor"] >= _WEB, "pocket breaks through floor")
            require(min(v["length"], v["width"]) >= v["diameter"] + 2 * _WEB, "pocket hits edge")
        if "drill" in ops:
            x, y = v["drill.offset_x"], v["drill.offset_y"]
            require(v["inset"] - v["bore"] / 2 >= _WEB, "drill hits edge")
            require(2 * min(x, y) - v["bore"] >= _WEB, "drills overlap")
            if "pocket" in ops:
                gap = math.hypot(x, y) - (v["bore"] + v["diameter"]) / 2
                require(gap >= _WEB, "drill intersects pocket")
    elif "ring" in ops:
        require(v["fit.min_diametral"] > 0, "possible interference at tolerance limits")
        require(v["diameter"] - v["tolerance"] - v["bore"] >= 2 * _WEB, "ring wall too thin")
        require(2 * v["wall"] - v["tolerance"] >= 2 * _WEB, "seat wall too thin")
    else:
        require(40 <= v["diameter"] <= 240 and v["height"] >= 20, "planter outside envelope")
        require(v["planter.inner_radius"] >= _WEB, "wall closes planter")
        require(v["height"] - v["floor"] >= _WEB, "floor closes planter")
        if "drain" in ops:
            radius = v["drain.radius"]
            spacing = 2 * radius * math.sin(math.pi / v["drains"])
            require(spacing - v["bore"] >= _WEB, "drains overlap")
            gap = v["planter.inner_radius"] - radius - v["bore"] / 2
            require(gap >= _WEB, "drain hits wall")
    return v, links


def validate(program: Program) -> None:
    """Check nominal inputs and dimensional conflicts before any native work."""
    _resolve(program)


def edit(program: Program, **updates: float) -> Program:
    """Allow simultaneous changes to source parameters only, preserving the original."""
    validate(program)
    result = Program(program.ops, {**program.values, **updates})
    validate(result)
    return result


def graph(program: Program) -> dict:
    _, links = _resolve(program)
    parts = [op for op in program.ops if op in ("plate", "ring", "seat", "planter", "saucer")]
    notes = ["Nominal geometry only. Review process limits, strength and printability."]
    if "ring" in parts:
        notes.append(
            "Diametral gap. Symmetric tolerance per mating diameter. No fit class assumed."
        )
    if "saucer" in parts:
        notes.append("Radial gap to peak envelope. Shared wall and floor. Flat contact at z=0.")
        if "drain" in program.ops:
            notes.append("The flat saucer floor can obstruct drain outlets. No flow path tested.")
    if "spiral" in program.ops:
        notes.append("Positive twist is counterclockwise from above as z increases. Raised relief.")
    return dict(
        schema="formacad.design.graph.v1",
        program=program.to_dict(),
        parts=parts,
        links=links,
        notes=notes,
    )


def _plate(v):
    code = [["box", v["length"], v["width"], v["thickness"]]]
    if "inset" in v:
        for i, j in product((-1, 1), repeat=2):
            x, y = i * v["drill.offset_x"], j * v["drill.offset_y"]
            code.append(["through", "top", x, y, v["bore"]])
    if "depth" in v:
        code.append(["blind", "top", 0, 0, v["diameter"], v["depth"]])
    return machining.build([*code, ["move", 0, 0, v["thickness"] / 2]])


def _annulus(outer, inner, height):
    return cq.Workplane("XY").circle(outer / 2).circle(inner / 2).extrude(height).val()


def _spiral(v):
    """Sweep one interpolated cosine edge per rib with seams at the valleys."""
    samples = 12
    pitch = math.radians(v["spiral.pitch_angle"])
    points = []
    for i in range(samples + 1):
        angle = pitch * i / samples
        r = v["planter.radius"] + v["planter.relief"] * (1 - math.cos(math.tau * i / samples)) / 2
        points.append(cq.Vector(r * math.cos(angle), r * math.sin(angle), 0))
    derivative = pitch * v["planter.radius"] / samples
    edge = cq.Edge.makeSpline(
        points,
        parameters=range(samples + 1),
        tangents=(
            cq.Vector(0, derivative, 0),
            cq.Vector(-derivative * math.sin(pitch), derivative * math.cos(pitch), 0),
        ),
        scale=False,
    )
    axis = (0, 0, 1)
    origin = (0, 0, 0)
    wire = cq.Wire.assembleEdges(
        [edge.rotate(origin, axis, j * v["spiral.pitch_angle"]) for j in range(v["ribs"])]
    )
    body = cq.Solid.extrudeLinearWithRotation(
        wire, [], origin, (0, 0, v["spiral.height"]), abs(v["twist"])
    )
    return body.mirror("XZ") if v["twist"] < 0 else body


def _vessel(outer, inner_radius, height, floor, drains=()):
    """Sew analytic sidewalls and perforated caps directly, avoiding spline booleans."""
    sides = []

    def surfaces(solid):
        ends = []
        for face in solid.Faces():
            if face.geomType() == "PLANE":
                ends.append(face)
            else:
                sides.append(face)
        low, high = sorted(ends, key=lambda cap: cap.Center().z)
        return low.outerWire(), high.outerWire()

    bottom, top = surfaces(outer)
    inside, lip = surfaces(cq.Solid.makeCylinder(inner_radius, height - floor, (0, 0, floor)))
    lower, upper = [], []
    for drain in drains:
        low, high = surfaces(drain)
        lower.append(low)
        upper.append(high)
    caps = [
        cq.Face.makeFromWires(top, [lip]),
        cq.Face.makeFromWires(bottom, lower),
        cq.Face.makeFromWires(inside, upper),
    ]
    return cq.Solid.makeSolid(cq.Shell.makeShell(sides + caps))


def _planter(v):
    if "ribs" in v:
        outer = _spiral(v)
    else:
        outer = cq.Solid.makeCylinder(v["planter.radius"], v["height"])
    drains = []
    for i in range(v.get("drains", 0)):
        a = math.radians(i * v["drain.pitch_angle"])
        r = v["drain.radius"]
        start = (r * math.cos(a), r * math.sin(a), 0)
        drains.append(cq.Solid.makeCylinder(v["bore"] / 2, v["drain.through"], start))
    return _vessel(outer, v["planter.inner_radius"], v["height"], v["floor"], drains)


def build(program: Program) -> dict[str, cq.Shape]:
    """Build individual named solids in their assembled placements, without fusing them."""
    v, _ = _resolve(program)
    ops = program.ops
    if "plate" in ops:
        parts = {"plate": _plate(v)}
    elif "ring" in ops:
        parts = {
            "ring": _annulus(v["ring.outer_diameter"], v["bore"], v["height"]),
            "seat": _annulus(v["seat.outer_diameter"], v["seat.inner_diameter"], v["seat.height"]),
        }
    else:
        parts = {"planter": _planter(v)}
        if "saucer" in ops:
            height = v["saucer.height"]
            outer = cq.Solid.makeCylinder(v["saucer.outer_radius"], height)
            saucer = _vessel(outer, v["saucer.inner_radius"], height, v["floor"])
            parts["saucer"] = saucer.translate((0, 0, v["saucer.bottom_z"]))
    for name, body in parts.items():
        require(
            body.isValid() and len(body.Solids()) == len(body.Shells()) == 1 and body.Volume() > 0,
            f"invalid {name} solid",
        )
    return {name: body.Solids()[0] for name, body in parts.items()}
