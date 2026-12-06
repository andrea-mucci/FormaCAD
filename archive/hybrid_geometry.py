"""Bounded dimension references, an editable primitive graph and a separate profile oracle."""

import math
import re

from .design import validate_edits

ZONES = (
    ("plate", "disk"),
    ("bore", "square", "boss", "pocket"),
    ("xholes", "yholes", "xposts", "yposts"),
    ("corners", "studs"),
)
ARITY = dict(
    plate=3,
    disk=2,
    bore=1,
    square=1,
    boss=2,
    pocket=2,
    xholes=1,
    yholes=1,
    xposts=2,
    yposts=2,
    corners=1,
    studs=2,
)
_ZONE = {op: i for i, zone in enumerate(ZONES) for op in zone}
_ADD = {"boss", "xposts", "yposts", "studs"}
MIN_MM, MAX_MM = 0.1, 1000.0
CLEARANCE = 0.01


def _parse(tokens, values):
    if not isinstance(values, (list, tuple)) or not 1 <= len(values) <= 9:
        raise ValueError("expected one to nine dimension slots")
    if any(type(v) not in (int, float) or not MIN_MM <= v <= MAX_MM for v in values):
        raise ValueError("dimensions must be finite millimeters from 0.1 to 1000")
    if (
        not isinstance(tokens, (list, tuple))
        or not 3 <= len(tokens) <= 13
        or any(type(t) is not str for t in tokens)
    ):
        raise ValueError("invalid recipe length or token type")
    if tokens[0] not in ZONES[0]:
        raise ValueError("missing stock")
    steps = []
    seen = set()
    i = 0
    while i < len(tokens):
        op = tokens[i]
        if op not in ARITY or (steps and _ZONE[op] <= _ZONE[steps[-1][0]]):
            raise ValueError("unknown, repeated or out-of-order operation")
        end = i + 1 + ARITY[op]
        refs = tokens[i + 1 : end]
        if len(refs) != ARITY[op] or not all(re.fullmatch(r"@[0-8]", t) for t in refs):
            raise ValueError("invalid operation arguments")
        indices = [int(t[1]) for t in refs]
        seen.update(indices)
        steps.append((op, indices))
        i = end
    if seen != set(range(len(values))):
        raise ValueError("out-of-range or unused dimension slot")
    return steps


def _positions(op, w, d):
    # Symbolic offsets for the editable graph. The oracle uses independent
    # numeric coordinates and extrudes all through openings in a single face.
    xs = [f"-{w}/4", f"{w}/4"]
    ys = [f"-{d}/4", f"{d}/4"]
    if op in ("xholes", "xposts"):
        return [(x, 0) for x in xs]
    if op in ("yholes", "yposts"):
        return [(0, y) for y in ys]
    if op in ("corners", "studs"):
        return [(x, y) for x in xs for y in ys]
    return [(0, 0)]


def _graph(tokens, values, steps):
    params = {f"p{i}": float(v) for i, v in enumerate(values)}
    stock, refs = steps[0]
    w, h = f"p{refs[0]}", f"p{refs[-1]}"
    d = f"p{refs[1]}" if stock == "plate" else w
    nodes = []

    def node(op, **kwargs):
        key = f"n{len(nodes)}"
        nodes.append(dict(id=key, op=op, **kwargs))
        return key

    if stock == "plate":
        final = node("box", x=f"-{w}/2", y=f"-{d}/2", z=0, w=w, d=d, h=h)
    else:
        final = node("cylinder", x=0, y=0, z=0, r=f"{w}/2", h=h)
    guards = []
    # Graph guards use strict positivity. Adjacent floats preserve inclusive endpoints.
    lo, hi = math.nextafter(MIN_MM, -math.inf), math.nextafter(MAX_MM, math.inf)
    for key in params:
        for expr in (f"{key}-{lo!r}", f"{hi!r}-{key}"):
            guards.append(
                dict(type="positive", expression=expr, reason="dimension outside pilot range")
            )
    gap = CLEARANCE / 2
    outer = "rect" if stock == "plate" else "circle"
    profiles = [[outer, 0, 0, f"{w}/2-{gap}", f"{d}/2-{gap}"]]
    for op, refs in steps[1:]:
        size = f"p{refs[0]}"
        if op in _ADD:
            z, height = h, f"p{refs[1]}"
        elif op == "pocket":
            depth = f"p{refs[1]}"
            guards.append(
                dict(
                    type="positive",
                    expression=f"{h}-{depth}-{CLEARANCE}",
                    reason="blind pocket needs a floor",
                )
            )
            z, height = f"{h}-{depth}", f"{depth}+1"
        else:
            z, height = -1, f"{h}+2"
        for x, y in _positions(op, w, d):
            half = f"{size}/2+{gap}"
            profiles.append(["rect" if op == "square" else "circle", x, y, half, half])
            if op == "square":
                tool = node("box", x=f"-{size}/2", y=f"-{size}/2", z=z, w=size, d=size, h=height)
            else:
                tool = node("cylinder", x=x, y=y, z=z, r=f"{size}/2", h=height)
            final = node("union" if op in _ADD else "cut", a=final, b=tool)
    if len(profiles) > 1:
        guards.append(dict(type="nested", profiles=profiles))
    graph = dict(
        parameters=params,
        nodes=nodes,
        final=final,
        metadata=dict(guards=guards, recipe=list(tokens), units="mm"),
    )
    validate_edits(graph)
    return graph


def validate(tokens, values):
    """Reject malformed and physically intersecting feature layouts before OCCT."""
    compile_graph(tokens, values)


def compile_graph(tokens, values):
    """Lower only fixed operation names and checked slot indices into arithmetic."""
    return _graph(tokens, values, _parse(tokens, values))


def _numeric(tokens, values):
    steps = _parse(tokens, values)
    _graph(tokens, values, steps)
    return [(op, [float(values[i]) for i in refs]) for op, refs in steps]


def _volume(steps):
    stock, dims = steps[0]
    h = dims[-1]
    area = dims[0] * dims[1] if stock == "plate" else math.pi * dims[0] ** 2 / 4
    terms = [area * h]
    for op, args in steps[1:]:
        count = 4 if op in ("corners", "studs") else 2 if op in ZONES[2] else 1
        area = args[0] ** 2 * (1 if op == "square" else math.pi / 4)
        depth = args[1] if len(args) == 2 else h
        terms.append((1 if op in _ADD else -1) * count * depth * area)
    return math.fsum(terms)


def analytical_volume(tokens, values):
    return _volume(_numeric(tokens, values))


def oracle(tokens, values):
    """Extrude a perforated face, then attach posts or remove a blind recess."""
    import cadquery as cq

    steps = _numeric(tokens, values)
    stock, dims = steps[0]
    w, h = dims[0], dims[-1]
    d = dims[1] if stock == "plate" else w
    face = cq.Workplane("XY")
    face = face.rect(w, d) if stock == "plate" else face.circle(w / 2)
    rows = {
        "center": [(0, 0)],
        "x": [(-w * 0.25, 0), (w * 0.25, 0)],
        "y": [(0, -d * 0.25), (0, d * 0.25)],
        "four": [
            (-w * 0.25, -d * 0.25),
            (w * 0.25, -d * 0.25),
            (-w * 0.25, d * 0.25),
            (w * 0.25, d * 0.25),
        ],
    }
    posts = []
    recess = None
    for op, args in steps[1:]:
        if op == "square":
            face = face.pushPoints(rows["center"]).rect(args[0], args[0])
        elif op == "pocket":
            recess = args
        else:
            pattern = (
                "four" if op in ("corners", "studs") else op[0] if op in ZONES[2] else "center"
            )
            if op in ("boss", "xposts", "yposts", "studs"):
                posts.extend(
                    cq.Workplane("XY", origin=(0, 0, h))
                    .pushPoints(rows[pattern])
                    .circle(args[0] / 2)
                    .extrude(args[1], combine=False)
                    .vals()
                )
            else:
                face = face.pushPoints(rows[pattern]).circle(args[0] / 2)
    shape = face.extrude(h).val()
    if recess:
        diameter, depth = recess
        tool = cq.Workplane("XY", origin=(0, 0, h)).circle(diameter / 2).extrude(-depth).val()
        shape = shape.cut(tool)
    if posts:
        shape = shape.fuse(*posts)
    if (
        not shape.isValid()
        or len(shape.Solids()) != 1
        or not math.isclose(shape.Volume(), _volume(steps), rel_tol=1e-8)
    ):
        raise ValueError("invalid reference solid or analytical volume disagreement")
    return shape.Solids()[0]
