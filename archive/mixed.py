"""Read a connected mix of Part operators and saved PartDesign profiles.

Only planar profile geometry can come from a cached proxy. Never substitute a
stored solid for a missing operand. The terminal BREP remains the reference.
"""

import math
from pathlib import Path
import tempfile

from . import legacy
from .classic_part import profile, vector
from .fc_aux import _links
from .fc_planes import pose, number, integer, flag
from .import_fc import IDENT, MIB, _read, _indexed, _value
from .turning import AUX, BODY, SK, PAD, REV, require, check_pose

POCKET = "PartDesign::Pocket"
GROOVE = "PartDesign::Groove"
WIRE = "Part::Part2DObjectPython"
PROFILES = {PAD, POCKET, GROOVE, REV}
OP = {
    "Part::Fuse": "fuse",
    "Part::MultiFuse": "fuse",
    "Part::Cut": "cut",
    "Part::Compound": "compound",
    "Part::Mirroring": "mirror",
}
PRIMITIVES = {"Part::Box": ["Length", "Width", "Height"], "Part::Cylinder": ["Radius", "Height"]}
OTHERS = AUX | {"App::Part", "App::DocumentObjectGroup", "Spreadsheet::Sheet"}
FINISH = set(legacy.FINISH) | {"Part::Fillet", "Part::Chamfer"}
SUPPORTED = FINISH | PROFILES | set(OP) | set(PRIMITIVES) | OTHERS | {BODY, SK, WIRE}


def candidate(types):
    return types <= SUPPORTED and bool(types & PROFILES) and bool(types & (set(OP) | {GROOVE}))


def member(p):
    return p["Shape"].find("Part").attrib["file"]


def stored(archive, p):
    import cadquery as cq

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "operand.brep"
        path.write_bytes(_read(archive, member(p), 32 * MIB))
        shape = cq.Shape.importBrep(str(path))
    require(shape.isValid(), "invalid saved operand")
    return shape


def wire_profile(shape):
    """Recover a single closed XY boundary as exact lines and three-point arcs."""
    import cadquery as cq
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.TopAbs import TopAbs_REVERSED
    from .geometry import _bounds

    require(
        shape.ShapeType() == "Wire"
        and shape.IsClosed()
        and 2 <= len(shape.Edges()) <= 256
        and max(map(abs, _bounds(shape)[2::3])) < 1e-7,
        "expected closed XY wire",
    )
    it = BRepTools_WireExplorer(shape.wrapped)
    loop = []
    while it.More():
        edge = cq.Edge(it.Current())
        require(edge.geomType() in {"LINE", "CIRCLE"}, "unsupported cached curve")
        a, b = [list(v.toTuple()[:2]) for v in (edge.startPoint(), edge.endPoint())]
        if edge.wrapped.Orientation() == TopAbs_REVERSED:
            a, b = b, a
        if not loop:
            loop.append(a)
        require(math.dist(loop[-1][-2:], a) < 1e-7, "disconnected cached wire")
        mid = list(edge.positionAt(0.5).toTuple()[:2]) if edge.geomType() == "CIRCLE" else []
        loop.append(mid + b)
        it.Next()
    require(
        len(loop) == 1 + len(shape.Edges()) and math.dist(loop[0], loop[-1][-2:]) < 1e-7,
        "incomplete cached wire",
    )
    loop[-1][-2:] = loop[0]
    return [["loop", *loop]]


def finish(archive, ps, p, t):
    if t in legacy.FINISH:
        base = p["Base"].find("LinkSub").attrib["value"]
        return dict(inputs=[base], **legacy.finish(archive, ps[base], p, t))

    # Older Part finishes store a count followed by little-endian edge index
    # and two radii. Convert equal-size selections to the shared edge mapper.
    import struct
    from xml.etree import ElementTree as ET

    check_pose(p)
    base = _value(p, "Base", "Link")
    raw = _read(archive, p["Edges"].find("FilletEdges").attrib["file"], 4 + 128 * 20)
    require(len(raw) >= 4, "short edge table")
    count = int.from_bytes(raw[:4], "little")
    require(count and len(raw) == 4 + 20 * count, "invalid edge table")
    entries = list(struct.iter_unpack("<Idd", raw[4:]))
    size = entries[0][1]
    require(
        math.isfinite(size)
        and size > 0
        and all(a == b == size and idx > 0 for idx, a, b in entries),
        "unsupported variable finish",
    )
    dim = "Radius" if t == "Part::Fillet" else "Size"
    props = {"Base": ET.Element("Property"), dim: ET.Element("Property")}
    ET.SubElement(props[dim], "Float", value=str(size))
    links = ET.SubElement(props["Base"], "LinkSub", value=base)
    for idx, _, _ in entries:
        ET.SubElement(links, "Sub", value=f"Edge{idx}")
    return dict(
        inputs=[base],
        **legacy.finish(archive, ps[base], props, t.replace("Part::", "PartDesign::")),
    )


def translate(root, archive):
    types = {k: v.attrib["type"] for k, v in _indexed(root.findall("Objects/Object")).items()}
    ps = {
        n: _indexed(o.findall("Properties/Property"))
        for n, o in _indexed(root.findall("ObjectData/Object")).items()
    }
    require(
        types.keys() == ps.keys()
        and candidate(set(types.values()))
        and len(types) <= 192
        and all(IDENT.fullmatch(k) for k in types),
        "unsupported mixed graph",
    )
    members = {}
    for name, t in types.items():
        if t == "App::Part":
            check_pose(ps[name])
        if t != BODY:
            continue
        p = ps[name]
        check_pose(p)
        group = _links(p, "Group")
        require(
            not _value(p, "BaseFeature", "Link", "")
            and len(group) == len(set(group))
            and not members.keys() & set(group),
            "ambiguous Body membership",
        )
        previous = ""
        for child in group:
            members[child] = name
            if types[child] in {SK, WIRE}:
                continue
            require(
                types[child] in PROFILES
                and _value(ps[child], "BaseFeature", "Link", "") == previous,
                "broken Body history",
            )
            previous = child
        require(previous and _value(p, "Tip", "Link") == previous, "invalid Body tip")

    params = {}
    used = set()
    cache = []
    frozen = []
    recipes = {}

    def parameter(key, v):
        require(key not in params and math.isfinite(v) and v > 0, "invalid mixed dimension")
        params[key] = v
        return key

    for n, t in types.items():
        p = ps[n]
        if t in OTHERS | {SK, WIRE}:
            continue
        require(not flag(p, "Suppressed"), "suppressed feature")
        if t == BODY:
            item = dict(kind="body", inputs=[_value(p, "Tip", "Link")])
        elif t in FINISH:
            item = finish(archive, ps, p, t)
        elif t in OP:
            check_pose(p)
            inputs = (
                _links(p, "Shapes")
                if t == "Part::MultiFuse"
                else _links(p, "Links")
                if t == "Part::Compound"
                else [_value(p, "Source", "Link")]
                if t == "Part::Mirroring"
                else [_value(p, k, "Link") for k in ("Base", "Tool")]
            )
            require(not members.keys() & set(inputs), "reference outside Body")
            item = dict(kind=OP[t], inputs=inputs)
            if item["kind"] == "mirror":
                item.update(origin=vector(p, "Base"), axis=vector(p, "Normal"))
        elif t in PRIMITIVES:
            if t == "Part::Cylinder":
                require(
                    number(p, "Angle", "360") == 360
                    and not number(p, "FirstAngle")
                    and not number(p, "SecondAngle"),
                    "partial cylinder",
                )
            origin, q = pose(p)
            item = dict(
                kind=t.split("::")[1].lower(),
                inputs=[],
                origin=origin,
                q=q,
                dims=[parameter(n + "_" + k, number(p, k)) for k in PRIMITIVES[t]],
            )
        else:
            if "Profile" in p:
                link = p["Profile"].find("LinkSub")
                require(link is not None and len(link) == 0, "partial profile")
                sk = link.attrib["value"]
            else:
                sk = _value(p, "Sketch", "Link")
            require(
                types.get(sk) in (SK, WIRE) and members.get(sk) == members.get(n),
                "missing or misplaced profile",
            )
            used.add(sk)
            sp = ps[sk]
            origin, q = pose(sp)
            if types[sk] == WIRE:
                check_pose(sp)
                curves = wire_profile(stored(archive, sp))
                cache.append(sk)
            else:
                curves = profile(sp)
            if n in members:
                prev = _value(p, "BaseFeature", "Link", "")
            else:
                support = sp.get("AttachmentSupport", sp.get("Support"))
                targets = (
                    set()
                    if support is None
                    else {
                        x.get("obj", x.get("value", ""))
                        for x in support.iter()
                        if x.tag in {"Link", "LinkSub"}
                    }
                    - {""}
                )
                require(
                    len(targets) <= 1 and not targets & members.keys(), "ambiguous sketch support"
                )
                prev = next(iter(targets), "")
            subtract = t in {POCKET, GROOVE}
            require(prev or not subtract, "missing subtractive base")
            item = dict(
                kind="turn" if t in (REV, GROOVE) else "pad",
                inputs=[prev] if prev else [],
                subtract=subtract,
                origin=origin,
                q=q,
                curves=curves,
                sketch=sk,
            )
            if item["kind"] == "turn":
                require(
                    abs(number(p, "Angle") - 360) < 1e-8 and not flag(p, "UseCustomVector"),
                    "expected full rotation",
                )
                item.update(axis=vector(p, "Axis"), center=vector(p, "Base"))
            else:
                mode = integer(p, "Type")
                require(
                    (mode == 0 or (mode == 1 and t == POCKET))
                    and integer(p, "SideType") in (0, 2)
                    and not flag(p, "UseCustomVector")
                    and _value(p, "AlongSketchNormal", "Bool", "true") in ("1", "true")
                    and all(
                        abs(number(p, k)) < 1e-8 for k in ("TaperAngle", "TaperAngle2", "Offset")
                    ),
                    "unsupported pad or pocket extent",
                )
                if mode:
                    from .geometry import _bounds

                    bounds = _bounds(stored(archive, ps[prev]))
                    span = 4 * (1 + math.hypot(*origin) + max(map(abs, bounds)) * math.sqrt(3))
                    length = span
                    frozen.append(n)
                else:
                    length = parameter(n + "_Length", number(p, "Length"))
                item.update(
                    length=length,
                    mid=flag(p, "Midplane") or integer(p, "SideType") == 2,
                    sign=-1 if flag(p, "Reversed") != subtract else 1,
                )
        recipes[n] = dict(name=n, **item)
    require(used == {k for k, t in types.items() if t in (SK, WIRE)}, "unused mixed profile")
    roots = recipes.keys() - {v for step in recipes.values() for v in step["inputs"]}
    require(len(roots) == 1, "expected one mixed terminal")
    terminal = roots.pop()
    ordered = []
    visiting = set()
    seen = set()

    def visit(name):
        if name in seen:
            return
        require(name in recipes and name not in visiting, "unresolved or cyclic mixed operand")
        visiting.add(name)
        for child in recipes[name]["inputs"]:
            visit(child)
        visiting.remove(name)
        seen.add(name)
        ordered.append(recipes[name])

    visit(terminal)
    require(seen == recipes.keys() and params, "incomplete mixed history or no editable dimensions")
    info = dict(
        expressions={
            n: [dict(e.attrib) for e in p["ExpressionEngine"].findall(".//Expression")]
            for n, p in ps.items()
            if "ExpressionEngine" in p
        },
        history_scope="profile_snapshot",
        source_recomputed=False,
        terminal_member=member(ps[terminal]),
        cached_planar_profiles=cache,
        frozen_through_extents=frozen,
        source_types=types,
        scope="Saved profiles and frames. Dimensions are independent. Source expressions, constraints, generated profile logic and through extents are frozen.",
    )
    return dict(
        parameters=params,
        nodes=[dict(id="body", op="mixed", steps=ordered)],
        final="body",
        metadata=info,
    )


def tool(step):
    return dict(
        id="tool",
        op="fc_planes",
        steps=[
            dict(
                kind="add",
                sketch=step["sketch"],
                curves=step["curves"],
                origin=step["origin"],
                q=step["q"],
                shift=0,
                length=step.get("length", 1),
                mid=step.get("mid", False),
                sign=step.get("sign", 1),
            )
        ],
    )


def resolve(node, params):
    from . import fc_planes
    from .design import expression, number

    require(node["op"] == "mixed" and 1 <= len(node["steps"]) <= 192, "invalid mixed history")
    steps = []
    seen = set()
    used = set()
    expanded = {}
    for raw in node["steps"]:
        s = dict(raw)
        k = s["kind"]
        inputs = s["inputs"]
        require(
            IDENT.fullmatch(s["name"])
            and s["name"] not in seen
            and len(set(inputs)) == len(inputs)
            and set(inputs) <= seen,
            "duplicate or unresolved mixed operand",
        )
        expanded[s["name"]] = 1 + sum(expanded[name] for name in inputs)
        require(expanded[s["name"]] <= 4096, "excessive mixed operand expansion")
        seen.add(s["name"])
        used.update(inputs)
        if k in ("pad", "turn"):
            require(
                len(inputs) <= 1
                and type(s["subtract"]) is bool
                and (inputs or not s["subtract"])
                and IDENT.fullmatch(s["sketch"]),
                "invalid mixed profile",
            )
            s["tool"] = fc_planes.resolve(tool(s), params)
        elif k in ("box", "cylinder"):
            s["dims"] = [expression(v, params)[0] for v in s["dims"]]
            require(
                not inputs and len(s["dims"]) == (3 if k == "box" else 2) and min(s["dims"]) > 0,
                "invalid primitive",
            )
        elif k in ("bevel", "round"):
            require(
                len(inputs) == 1
                and number(s["size"]) > 0
                and 1 <= len(s["edges"]) <= 128
                and all(
                    len(e) == 6 and all(math.isfinite(number(v)) for v in e) for e in s["edges"]
                ),
                "invalid mixed finish",
            )
        elif k in ("mirror", "body"):
            require(len(inputs) == 1, "expected unary operation")
        elif k in ("compound", "fuse", "cut"):
            require(
                2 <= len(inputs) <= 128 and (k != "cut" or len(inputs) == 2),
                "invalid mixed operands",
            )
        else:
            raise ValueError("unknown mixed operation")
        frames = {
            "pad": ("origin", "q"),
            "turn": ("origin", "q", "axis", "center"),
            "box": ("origin", "q"),
            "cylinder": ("origin", "q"),
            "mirror": ("origin", "axis"),
        }
        for key in frames.get(k, ()):
            v = list(map(number, s[key]))
            require(
                len(v) == (4 if key == "q" else 3)
                and (key != "q" or abs(math.hypot(*v) - 1) < 1e-8)
                and (key != "axis" or math.hypot(*v) > 1e-9),
                "invalid mixed frame",
            )
            s[key] = v
        steps.append(s)
    require(seen - used == {steps[-1]["name"]}, "disconnected mixed history")
    return steps


def build(steps):
    import cadquery as cq
    from OCP.gp import gp_Trsf, gp_Quaternion, gp_Vec
    from . import fc_planes

    def location(s):
        tr = gp_Trsf()
        tr.SetRotation(gp_Quaternion(*s["q"]))
        tr.SetTranslationPart(gp_Vec(*s["origin"]))
        return cq.Location(tr)

    shapes = {}
    for s in steps:
        k = s["kind"]
        args = [shapes[x] for x in s["inputs"]]
        if k == "body":
            shape = args[0]
        elif k in ("bevel", "round"):
            from .geometry import _bounds

            (solid,) = args[0].Solids()
            edges = solid.Edges()
            indices = legacy.match_edges(s["edges"], _bounds(solid), map(_bounds, edges))
            picked = [edges[i] for i in indices]
            shape = (
                solid.fillet(s["size"], picked)
                if k == "round"
                else solid.chamfer(s["size"], None, picked)
            ).clean()
        elif k == "mirror":
            shape = args[0].mirror(tuple(s["axis"]), tuple(s["origin"]))
        elif k == "compound":
            shape = cq.Compound.makeCompound(args)
        elif k == "fuse":
            shape = args[0].fuse(*args[1:]).clean()
        elif k == "cut":
            shape = args[0].cut(args[1]).clean()
        elif k in ("box", "cylinder"):
            fn = cq.Solid.makeBox if k == "box" else cq.Solid.makeCylinder
            shape = fn(*s["dims"]).moved(location(s))
        else:
            if k == "pad":
                shape = fc_planes.build(s["tool"])
            else:
                # Build radial wires directly in their saved sketch frame.
                wires = []
                for kind, *points in s["curves"]:
                    require(kind == "loop", "expected radial line and arc loops")
                    prev = (*points[0], 0)
                    edges = []
                    for p in points[1:]:
                        end = (*p[-2:], 0)
                        edges.append(
                            cq.Edge.makeLine(prev, end)
                            if len(p) == 2
                            else cq.Edge.makeThreePointArc(prev, (*p[:2], 0), end)
                        )
                        prev = end
                    wires.append(cq.Wire.assembleEdges(edges).moved(location(s)))
                end = tuple(a + b for a, b in zip(s["center"], s["axis"]))
                from cadquery.occ_impl.shapes import sortWiresByBuildOrder

                parts = [
                    cq.Solid.revolve(outer, inner, 360, tuple(s["center"]), end)
                    for outer, *inner in sortWiresByBuildOrder(wires)
                ]
                shape = parts[0] if len(parts) == 1 else cq.Compound.makeCompound(parts)
            if args:
                shape = (args[0].cut(shape) if s["subtract"] else args[0].fuse(shape)).clean()
        require(
            not shape.wrapped.IsNull()
            and shape.isValid()
            and 0 < len(shape.Solids()) <= 512
            and shape.Volume() > 0,
            "invalid mixed intermediate",
        )
        shapes[s["name"]] = shape
    return shape
