"""Parametric draft compiler for the closed text-to-CAD grammar.

Dimensions in mm, angles in degrees. Parts share an XY centre and a vertical
axis. The program is the only editable input. Links are regenerated from a
fixed dependency graph on every edit, including when opening a saved program.
No expressions, paths or executable source are accepted from the decoder.
"""

from decimal import Decimal, localcontext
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


def _mechanism_links(link, spacer):
    """Two outward-facing flanges. The housing midplane is the axial datum."""
    link("shaft.top_z", "divide", "length", 2)
    link("shaft.bottom_z", "multiply", "shaft.top_z", -1)
    link("bushing.inner_diameter", "add", "diameter", "clearance")
    link("bushing.wall_allowance", "multiply", "wall", 2)
    link("bushing.outer_diameter", "add", "bushing.inner_diameter", "bushing.wall_allowance")
    # Each flange projects by half the barrel wall on each side.
    link("bushing.flange_diameter", "add", "bushing.outer_diameter", "wall")
    link("housing.inner_diameter", "add", "bushing.outer_diameter", "clearance")
    link("housing.wall_allowance", "multiply", "shell", 2)
    link("housing.outer_diameter", "add", "housing.inner_diameter", "housing.wall_allowance")
    link("housing.top_z", "divide", "span", 2)
    link("housing.bottom_z", "multiply", "housing.top_z", -1)
    link("bushing_upper.tip_z", "subtract", "housing.top_z", "height")
    link("bushing_upper.end_z", "add", "housing.top_z", "flange")
    link("bushing_lower.tip_z", "add", "housing.bottom_z", "height")
    link("bushing_lower.end_z", "subtract", "housing.bottom_z", "flange")
    link("shaft.projection", "subtract", "shaft.top_z", "bushing_upper.end_z")
    link("bushing.separation", "subtract", "bushing_upper.tip_z", "bushing_lower.tip_z")
    if spacer:
        link("spacer.length", "copy", "bushing.separation")
        link("spacer.inner_diameter", "copy", "bushing.inner_diameter")
        link("spacer.outer_diameter", "copy", "bushing.outer_diameter")
    link("fit.stack", "multiply", "tolerance", 2)
    link("fit.min_diametral", "subtract", "clearance", "fit.stack")
    link("fit.max_diametral", "add", "clearance", "fit.stack")
    link("housing.max_bore", "add", "housing.inner_diameter", "tolerance")
    link("flange.overlap", "subtract", "bushing.flange_diameter", "housing.max_bore")
    link("flange.min_land", "divide", "flange.overlap", 2)


def _links(program, *, legacy=False, decimal=False):
    """Emit the same typed, topologically sorted dependencies consumed by build."""
    result = []
    values = dict(program.values)
    if decimal:
        values = {k: Decimal(str(v)) for k, v in values.items()}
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
    elif "shaft" in ops:
        _mechanism_links(link, "spacer" in ops)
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
            if "drain" in ops and not legacy:
                # Preserve both component datums and the saucer's external depth.
                link("drain.bore_radius", "divide", "bore", 2)
                link("drain.inside_edge", "subtract", "drain.radius", "drain.bore_radius")
                link("saucer.pedestal", "subtract", "drain.inside_edge", 1)
                link("saucer.recess_z", "copy", -2)
                link("saucer.web", "add", "floor", "saucer.recess_z")
    return result


def _resolve(program, *, legacy=False):
    require(isinstance(program, Program), "expected an editable program")
    for key, value in program.values.items():
        if key == "twist":
            require(5 <= abs(value) <= 180, "twist must have magnitude 5 to 180 degrees")
        else:
            lo, hi = _LIMITS.get(key, (_WEB, 500))
            require(lo <= value <= hi, f"{key} outside supported range")
    links = _links(program, legacy=legacy)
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
    elif "shaft" in ops:
        # Re-evaluate the same dependency graph in decimal for eligibility.
        # Cancellation in a difference of two diameters can flip a strict or
        # inclusive boundary. Stored links and the OCCT interface stay floats.
        with localcontext() as context:
            context.prec = 32
            exact = {k: Decimal(str(x)) for k, x in program.values.items()}
            exact.update((node["name"], node["value"]) for node in _links(program, decimal=True))
            web = Decimal(str(_WEB))
            require(
                exact["fit.min_diametral"] > Decimal("0.0001"),
                "possible interference at tolerance limits",
            )
            require(exact["diameter"] - exact["tolerance"] >= web, "shaft diameter too small")
            require(exact["wall"] - exact["tolerance"] >= web, "bushing wall too thin at limits")
            require(
                exact["shell"] - exact["tolerance"] / 2 >= web, "housing wall too thin at limits"
            )
            require(exact["flange.min_land"] >= web, "insufficient flange support at bore limit")
            require(
                exact["housing.outer_diameter"] >= exact["bushing.flange_diameter"],
                "flange overhang",
            )
            require(exact["shaft.projection"] >= web, "shaft does not project at both ends")
            require(exact["bushing.separation"] >= web, "insufficient separation between bushings")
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
            if "saucer" in ops and not legacy:
                require(v["saucer.web"] >= _WEB, "insufficient floor below drain recess")
                require(v["saucer.pedestal"] >= _WEB, "insufficient drain pedestal")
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


def _graph(program: Program, *, legacy=False) -> dict:
    _, links = _resolve(program, legacy=legacy)
    parts = [op for op in program.ops if op in ("plate", "ring", "seat", "planter", "saucer")]
    notes = ["Nominal geometry only. Review process limits, strength and printability."]
    schema = "formacad.design.graph.v1"
    if "shaft" in program.ops:
        schema = "formacad.design.graph.v2"
        parts = ["shaft", "housing", "bushing_lower", "bushing_upper"]
        if "spacer" in program.ops:
            parts.append("spacer")
        notes.extend(
            [
                "Coaxial parts centred on the housing midplane. Flange overhang is half the bushing wall.",
                "Shared diametral gap and symmetric tolerance per mating diameter at both interfaces.",
                "Nominal axial contacts only. Check axial tolerances, retention, motion and loads independently.",
            ]
        )
    if "ring" in parts:
        notes.append(
            "Diametral gap. Symmetric tolerance per mating diameter. No fit class assumed."
        )
    if "saucer" in parts:
        if "drain" in program.ops and not legacy:
            schema = "formacad.design.graph.v2"
            notes.append(
                "Radial gap to peak envelope. The saucer floor has a 2 mm annular recess "
                "beneath the drains and a central support at z=0. Flow and stability untested."
            )
        else:
            notes.append("Radial gap to peak envelope. Shared wall and floor. Flat contact at z=0.")
            if "drain" in program.ops:
                notes.append(
                    "The flat saucer floor can obstruct drain outlets. No flow path tested."
                )
    if "spiral" in program.ops:
        notes.append("Positive twist is counterclockwise from above as z increases. Raised relief.")
    return dict(
        schema=schema,
        program=program.to_dict(),
        parts=parts,
        links=links,
        notes=notes,
    )


def graph(program: Program) -> dict:
    return _graph(program)


def matches_graph(program: Program, record: dict) -> bool:
    """Compare all links, including original flat-tray drafts, before regeneration."""
    if {"drain", "saucer"} <= set(program.ops) and record.get(
        "schema"
    ) == "formacad.design.graph.v1":
        return _graph(program, legacy=True) == record
    return graph(program) == record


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


def _turned(*profile):
    """Revolve one closed radial/axial profile about global Z."""
    return cq.Workplane("XZ").polyline(profile).close().revolve().val()


def _mechanism(v):
    inner = v["bushing.inner_diameter"] / 2
    outer = v["bushing.outer_diameter"] / 2
    rim = v["bushing.flange_diameter"] / 2

    def bushing(name, shoulder):
        tip, end = v[name + ".tip_z"], v[name + ".end_z"]
        return _turned(
            (inner, tip),
            (outer, tip),
            (outer, shoulder),
            (rim, shoulder),
            (rim, end),
            (inner, end),
        )

    parts = {
        "shaft": cq.Solid.makeCylinder(v["diameter"] / 2, v["length"], (0, 0, v["shaft.bottom_z"])),
        "housing": _annulus(
            v["housing.outer_diameter"], v["housing.inner_diameter"], v["span"]
        ).translate((0, 0, v["housing.bottom_z"])),
        "bushing_lower": bushing("bushing_lower", v["housing.bottom_z"]),
        "bushing_upper": bushing("bushing_upper", v["housing.top_z"]),
    }
    if "spacer.length" in v:
        sleeve = _annulus(
            v["spacer.outer_diameter"], v["spacer.inner_diameter"], v["spacer.length"]
        )
        parts["spacer"] = sleeve.translate((0, 0, v["bushing_lower.tip_z"]))
    return parts


def _saucer(v):
    outer, inner = v["saucer.outer_radius"], v["saucer.inner_radius"]
    top, bottom = v["saucer.lip_z"], v["saucer.bottom_z"]
    if "saucer.pedestal" in v:
        support, recess = v["saucer.pedestal"], v["saucer.recess_z"]
        return _turned(
            (0, bottom),
            (outer, bottom),
            (outer, top),
            (inner, top),
            (inner, recess),
            (support, recess),
            (support, 0),
            (0, 0),
        )
    height = v["saucer.height"]
    shell = _vessel(cq.Solid.makeCylinder(outer, height), inner, height, v["floor"])
    return shell.translate((0, 0, bottom))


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
    elif "shaft" in ops:
        parts = _mechanism(v)
    else:
        parts = {"planter": _planter(v)}
        if "saucer" in ops:
            parts["saucer"] = _saucer(v)
    for name, body in parts.items():
        require(
            body.isValid() and len(body.Solids()) == len(body.Shells()) == 1 and body.Volume() > 0,
            f"invalid {name} solid",
        )
    return {name: body.Solids()[0] for name, body in parts.items()}
