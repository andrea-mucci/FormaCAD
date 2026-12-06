"""Translate a restricted planar Sketcher system to affine coordinate expressions.

A rectangle has four scalar bounds. Each circle has two centre coordinates and a
radius. Only linear constraints on those unknowns are accepted. Unconstrained
coordinates retain the saved value, and unresolved relations cause rejection.
"""

from fractions import Fraction
import math

from .design import expression
from .import_fc import _number

TOL = 1e-6
NAMES = {
    1: "Coincident",
    2: "Horizontal",
    3: "Vertical",
    6: "Distance",
    7: "DistanceX",
    8: "DistanceY",
    11: "Radius",
    12: "Equal",
    13: "PointOnObject",
    14: "Symmetric",
    18: "Diameter",
}


def require(test, reason):
    if not test:
        raise ValueError(reason)


def add(a, b, scale=1):
    result = dict(a)
    for k, v in b.items():
        result[k] = result.get(k, 0) + scale * v
        if not result[k]:
            del result[k]
    return result


def mul(a, k):
    return {i: v * k for i, v in a.items() if v * k}


def render(row):
    terms = []
    for text, weight in row.items():
        if weight == 1:
            terms.append(f"({text})")
        else:
            terms.append(f"({weight})*({text})")
    return "+".join(terms) or "0"


def solve(equations, values, params):
    # Integer keys denote unknown coordinates. String keys denote expressions
    # in the independent dimensional drivers. Exact rational row reduction
    # avoids introducing rounded coefficients into symmetric relations.
    pivots = {}
    for eq in equations:
        for k, row in pivots.items():
            if k in eq:
                eq = add(eq, row, -eq[k])
        cols = [k for k in eq if isinstance(k, int)]
        if not cols:
            require(not eq, "inconsistent or redundant sketch dimensions")
            continue
        k = max(cols)
        row = mul(eq, Fraction(1, eq[k]))
        for j, other in pivots.items():
            if k in other:
                pivots[j] = add(other, row, -other[k])
        pivots[k] = row
    free = [i for i in range(len(values)) if i not in pivots]
    result = []
    for i, value in enumerate(values):
        if i not in pivots:
            result.append(repr(value))
            continue
        row = dict(pivots[i])
        del row[i]
        for k in free:
            if k in row:
                weight = row.pop(k)
                row = add(row, {repr(values[k]): weight})
        text = render(mul(row, -1))
        require(
            abs(expression(text, params)[0] - value) < TOL, "stored sketch differs from constraints"
        )
        result.append(text)
    return result, free


def geometry(prop):
    items = prop.find("GeometryList")
    require(
        items is not None and 1 <= len(items) <= 68 and len(items) == int(items.get("count")),
        "invalid sketch geometry list",
    )
    result = []
    for g in items:
        tag = {
            "Part::GeomLineSegment": "LineSegment",
            "Part::GeomCircle": "Circle",
            "Part::GeomPoint": "Point",
        }.get(g.get("type"))
        require(tag is not None and g.find(tag) is not None, "unsupported sketch geometry")
        ext = g.find("GeoExtensions/GeoExtension[@type='Sketcher::SketchGeometryExtension']")
        flag = None if ext is None else bool(int(ext.get("geometryModeFlags", "0"), 2) & 2)
        explicit = g.find("Construction")
        construction = bool(flag) if explicit is None else explicit.get("value") in ("1", "true")
        require(
            flag is None or explicit is None or flag == construction,
            "conflicting construction flags",
        )
        result.append(
            dict(
                type=tag,
                construction=construction,
                values={k: _number(v) for k, v in g.find(tag).attrib.items()},
            )
        )
    return result


def loops(items):
    lines = {}
    circles = {}
    for i, g in enumerate(items):
        if g["construction"]:
            continue
        v = g["values"]
        if g["type"] == "LineSegment":
            require(abs(v["StartZ"]) + abs(v["EndZ"]) < TOL, "nonplanar line")
            lines[i] = [(v[p + "X"], v[p + "Y"]) for p in ("Start", "End")]
        elif g["type"] == "Circle":
            require(
                abs(v["CenterZ"]) + abs(v["NormalX"]) + abs(v["NormalY"]) < TOL
                and abs(abs(v["NormalZ"]) - 1) < TOL
                and v["Radius"] > TOL,
                "invalid XY circle",
            )
            circles[i] = [v["CenterX"], v["CenterY"], v["Radius"]]
        else:
            raise ValueError("unsupported profile element")
    values = []
    points = {(-1, 1): ({}, {}), (-2, 1): ({}, {})}
    sizes = {}
    radii = {}
    if lines:
        require(len(lines) == 4, "only four-edge rectangular outlines supported")
        coords = list(zip(*(pt for ends in lines.values() for pt in ends)))
        for axis in coords:
            require(max(axis) - min(axis) > 2 * TOL, "degenerate rectangle")
            values.extend([min(axis), max(axis)])

        def index(v, k):
            for j in (k, k + 1):
                if abs(v - values[j]) < TOL:
                    return j
            raise ValueError("nonrectangular corner")

        edges = set()
        for i, ends in lines.items():
            a, b = [(index(x, 0), index(y, 2)) for x, y in ends]
            require((a[0] == b[0]) != (a[1] == b[1]), "non-axis-aligned or zero-length edge")
            edges.add(tuple(sorted((a, b))))
            points[i, 1] = ({a[0]: 1}, {a[1]: 1})
            points[i, 2] = ({b[0]: 1}, {b[1]: 1})
            sizes[i] = {2: -1, 3: 1} if a[0] == b[0] else {0: -1, 1: 1}
        require(len(edges) == 4, "duplicate rectangle edge")
    require(lines or circles, "empty profile")
    order = sorted(circles, key=lambda i: -circles[i][2])
    for j, i in enumerate(order):
        x, y, r = circles[i]
        if lines:
            require(
                values[0] + r < x < values[1] - r and values[2] + r < y < values[3] - r,
                "circle outside rectangular profile",
            )
        for k in order[:j]:
            a, b, s = circles[k]
            dist = math.hypot(x - a, y - b)
            if not lines and k == order[0]:
                require(dist + r < s, "circle outside outer profile")
            else:
                require(dist > r + s, "overlapping or nested inner loops")
        n = len(values)
        values.extend([x, y, r])
        points[i, 3] = ({n: 1}, {n + 1: 1})
        radii[i] = sizes[i] = {n + 2: 1}
    return values, points, sizes, radii, order, bool(lines)


def profile(props, driver, params):
    items = geometry(props["Geometry"])
    values, points, sizes, radii, order, rectangle = loops(items)
    group = props["Constraints"].find("ConstraintList")
    require(
        group is not None and len(group) <= 256 and len(group) == int(group.get("count")),
        "invalid sketch constraint list",
    )
    constraints = []
    equations = []

    def point(i, pos):
        require((i, pos) in points, "unsupported sketch point reference")
        return points[i, pos]

    def equal(a, b):
        equations.append(add(a, b, -1))

    for idx, c in enumerate(group):
        typ = int(c.attrib["Type"])
        saved = dict(index=idx, kind=NAMES.get(typ, "unsupported"), attributes=dict(c.attrib))
        constraints.append(saved)
        if c.get("IsActive", "1") == "0" or c.get("IsDriving", "1") == "0":
            saved["status"] = "inactive" if c.get("IsActive") == "0" else "reference"
            continue
        require(typ in NAMES, f"unsupported driving sketch constraint {typ}")
        i, j, k = [int(c.get(n, "-2000")) for n in ("First", "Second", "Third")]
        p, q, t = [int(c.get(n + "Pos", "0")) for n in ("First", "Second", "Third")]
        saved["status"] = "translated"
        if typ in (6, 7, 8, 11, 18):
            value = driver(idx, c.get("Name", ""), _number(c.attrib["Value"]))
            saved["driver"] = value
            rhs = {value: 1}
        if typ == 1:
            for a, b in zip(point(i, p), point(j, q)):
                equal(a, b)
        elif typ in (2, 3):
            axis = 1 if typ == 2 else 0
            a, b = (point(i, p), point(j, q)) if p else (point(i, 1), point(i, 2))
            equal(a[axis], b[axis])
        elif typ == 6:
            require(
                i in sizes and i not in radii and not p and j == -2000,
                "unsupported distance constraint",
            )
            equal(sizes[i], rhs)
        elif typ in (7, 8):
            axis = typ - 7
            if not p:
                a, b = point(i, 1), point(i, 2)
            elif j == -2000:
                a, b = point(-1, 1), point(i, p)
            else:
                a, b = point(i, p), point(j, q)
            equal(add(b[axis], a[axis], -1), rhs)
        elif typ in (11, 18):
            require(i in radii, "radius or diameter requires a circle")
            equal(mul(radii[i], 2 if typ == 18 else 1), rhs)
        elif typ == 12:
            require(
                i in sizes and j in sizes and (i in radii) == (j in radii),
                "unsupported equal constraint",
            )
            equal(sizes[i], sizes[j])
        elif typ == 13:
            require(j in (-1, -2), "only point-on-axis is supported")
            equal(point(i, p)[1 if j == -1 else 0], {})
        elif typ == 14:
            a, b = point(i, p), point(j, q)
            if t:
                for u, v, w in zip(a, b, point(k, t)):
                    equal(add(u, v), mul(w, 2))
            else:
                require(k in (-1, -2), "unsupported symmetry axis")
                axis = 1 if k == -1 else 0
                equal(a[axis], mul(b[axis], -1))
                equal(a[1 - axis], b[1 - axis])
    solved, free = solve(equations, values, params)
    profiles = []
    if rectangle:
        x, u, y, v = solved[:4]
        profiles.append(dict(op="box", x=x, y=y, w=f"({u})-({x})", d=f"({v})-({y})"))
    for i in order:
        n = next(iter(radii[i]))
        x, y, r = solved[n - 2 : n + 1]
        profiles.append(dict(op="cylinder", x=x, y=y, r=r))
    return profiles, dict(
        geometry=items,
        constraints=constraints,
        frozen_coordinate_indices=free,
        coordinate_expressions=solved,
    )
