"""Legacy Part extrusions and fully revolved stock with a finite axial pocket."""

import copy
import math
from .import_fc import _indexed, _value, IDENT
from .turning import SK, require, coords, check_pose, same
from .fc_planes import outline, pose, flag, number, integer

EXT = "Part::Extrusion"
REV = "Part::Revolution"
CUT = "PartDesign::Pocket"
TYPES = ({SK, EXT}, {SK, REV, CUT})


def profile(ps):
    # Older archives omit AngleXU for the standard positive-Z local arc frame.
    ps = copy.deepcopy(ps)
    for arc in ps["Geometry"].findall(".//ArcOfCircle"):
        if "AngleXU" not in arc.attrib:
            require(
                same(coords(arc, "NormalX NormalY NormalZ"), (0, 0, 1)),
                "ambiguous legacy arc frame",
            )
            arc.set("AngleXU", "0")
    return outline(ps)


def scaled(curves, key):
    require(all(c[0] == "loop" for c in curves), "expected connected line and arc loops")
    return [
        [[0 if abs(v) < 1e-12 else f"({v:.15g})*{key}" for v in pt] for pt in loop[1:]]
        for loop in curves
    ]


def vector(p, name):
    return coords(p[name].find("PropertyVector"), "valueX valueY valueZ")


def radial_stock(curves):
    """Keep shallow tapers analytic when a general revolution would flatten them."""

    def radius(x):
        return 0 if abs(x) < 1e-12 else f"({x:.15g})*StockScale"

    def revolve(name, loops):
        return dict(
            id=name,
            op="revolve",
            plane="XZ",
            angle=360,
            loops=[
                [[radius(v) if i % 2 == 0 else v for i, v in enumerate(pt)] for pt in loop]
                for loop in loops
            ],
        )

    require(all(c[0] == "loop" for c in curves), "expected radial loops")
    loops = [c[1:] for c in curves]
    fallback = [revolve("Stock", loops)]
    if len(loops) != 1:
        return fallback
    # Rotate the closed edge sequence to start on the lower end of the axis.
    edges = loops[0][1:]
    bottom = min(p[-1] for p in edges)
    starts = [i for i, p in enumerate(edges) if abs(p[-2]) < 1e-10 and p[-1] == bottom]
    if len(starts) != 1:
        return fallback
    k = starts[0] + 1
    path = edges[k:] + edges[:k]
    if abs(path[0][-2]) < 1e-10:
        rev = []
        for i in reversed(range(len(path))):
            rev.append(path[i][:-2] + path[i - 1][-2:])
        path = rev
    if len(path[0]) != 2 or path[0][0] <= 0 or path[0][1] != bottom:
        return fallback
    segments = []
    for i, pt in enumerate(path[1:], 1):
        if len(pt) != 2 or pt[0] <= 0:
            return fallback
        a, z = path[i - 1][-2:]
        b, end = pt
        if end == z and b > a and segments:
            if any(v[-1] < z - 1e-8 for v in path[i:-1]) or abs(path[-2][-2]) > 1e-8:
                return fallback
            head = [[0, z], *path[i:-1], [0, z]]
            nodes = [revolve("Head", [head])]
            previous = "Head"
            for j, segment in enumerate(reversed(segments)):
                name = f"Band{j}"
                dest = "Stock" if j == len(segments) - 1 else f"Joined{j}"
                nodes.extend(
                    [dict(id=name, **segment), dict(id=dest, op="union", a=previous, b=name)]
                )
                previous = dest
            return nodes
        if end <= z:
            return fallback
        if abs(a - b) < 1e-12:
            segments.append(dict(op="cylinder", r=radius(a), x=0, y=0, z=z, h=end - z))
        else:
            segments.append(dict(op="frustum", lower=radius(a), upper=radius(b), z=z, h=end - z))
    return fallback


def translate(root):
    types = {k: v.attrib["type"] for k, v in _indexed(root.findall("Objects/Object")).items()}
    data = _indexed(root.findall("ObjectData/Object"))
    require(
        types.keys() == data.keys()
        and set(types.values()) in TYPES
        and all(IDENT.fullmatch(k) for k in types),
        "invalid classic object graph",
    )
    props = {k: _indexed(v.findall("Properties/Property")) for k, v in data.items()}

    def one(t):
        names = [k for k, v in types.items() if v == t]
        require(len(names) == 1, "ambiguous classic feature")
        return names[0], props[names[0]]

    if EXT in types.values():
        sk, sp = one(SK)
        final, p = one(EXT)
        check_pose(p)
        check_pose(sp)
        require(
            _value(p, "Base", "Link") == sk
            and flag(p, "Solid")
            and not any(flag(p, k) for k in ("Reversed", "Symmetric"))
            and all(abs(number(p, k)) < 1e-9 for k in ("TaperAngle", "TaperAngleRev", "LengthRev")),
            "expected straight solid extrusion",
        )
        x, y, z = vector(p, "Dir")
        require(abs(x) + abs(y) < 1e-10 and abs(z) > 1e-8, "expected axial direction")
        length = number(p, "LengthFwd") or abs(z)
        require(length > 0, "invalid length")
        start = 0 if z > 0 else "-Length"
        require(not integer(p, "DirMode"), "unsupported extrusion direction mode")
        curves = profile(sp)
        params = dict(Length=length)
        if len(curves) == 1 and curves[0][0] == "circle":
            _, x, y, r = curves[0]
            params["Radius"] = r
            nodes = [dict(id="Stock", op="cylinder", x=x, y=y, z=start, r="Radius", h="Length")]
        else:
            params["ProfileScale"] = 1.0
            nodes = [
                dict(
                    id="Stock",
                    op="extrude",
                    loops=scaled(curves, "ProfileScale"),
                    z=start,
                    h="Length",
                )
            ]
    else:
        rev, r = one(REV)
        final, p = one(CUT)
        check_pose(r)
        check_pose(p)
        require(
            flag(r, "Solid")
            and abs(number(r, "Angle") - 360) < 1e-8
            and same(vector(r, "Axis"), (0, 0, 1))
            and same(vector(r, "Base"), (0, 0, 0)),
            "expected a full revolution around Z",
        )
        a, b = _value(r, "Source", "Link"), _value(p, "Sketch", "Link")
        require(
            a != b and {a, b} == {k for k, t in types.items() if t == SK}, "unexpected sketches"
        )
        origin, q = pose(props[a])
        require(
            same(origin, (0, 0, 0))
            and any(
                same(q, v) or same(q, [-x for x in v])
                for v in [(0.5,) * 4, (math.sqrt(0.5), 0, 0, math.sqrt(0.5))]
            ),
            "expected vertical radial sketch",
        )
        pos, rot = pose(props[b])
        require(
            same(pos[:2], (0, 0))
            and same(rot[:3], (0, 0, 0))
            and _value(props[b], "Support", "LinkSub") == rev,
            "expected axial pocket support",
        )
        require(
            integer(p, "Type") == 0
            and not flag(p, "Midplane")
            and not flag(p, "Reversed")
            and number(p, "Length") > 0,
            "expected finite pocket",
        )
        # A full turn is invariant to the radial sketch azimuth. Keep the
        # axial coordinates fixed when resizing stock radii.
        params = dict(StockScale=1.0, PocketScale=1.0, Depth=number(p, "Length"))
        nodes = [
            *radial_stock(profile(props[a])),
            dict(
                id="Tool",
                op="extrude",
                loops=scaled(profile(props[b]), "PocketScale"),
                z=f"({pos[2]!r})-Depth",
                h="Depth",
            ),
            dict(id="Result", op="cut", a="Stock", b="Tool"),
        ]
    info = dict(
        history_scope="profile_snapshot",
        terminal_member=p["Shape"].find("Part").attrib["file"],
        source_recomputed=False,
        feature_types=types,
        scope="Saved profiles. New scale controls are synthetic. Original constraints and attachment remapping are frozen.",
        constraints={
            k: [dict(c.attrib) for c in data[k].findall(".//Constrain")]
            for k, t in types.items()
            if t == SK
        },
    )
    return dict(parameters=params, nodes=nodes, final=nodes[-1]["id"], metadata=info)
