"""Recover a whole single-Body history in its saved sketch frames.

Supported principal-plane sketches with external links use the native solver.
Other profiles keep editable depths and normal offsets on their saved frames.
"""

import math
from .import_fc import _indexed, _value, _number
from .turning import AUX, BODY, PAD, SK, require, coords, check_pose, construction, segment, chains

POCKET = "PartDesign::Pocket"
SPHERE = "PartDesign::AdditiveSphere"
PLANE = "PartDesign::Plane"
LINEAR = "PartDesign::LinearPattern"
POLAR = "PartDesign::PolarPattern"
OPS = {PAD, POCKET, SPHERE, LINEAR, POLAR}


def needs_frames(root, types):
    if root.find(".//Geometry/ArcOfCircle") is not None and ({POCKET, SPHERE} & types):
        return True
    sketches = {o.get("name") for o in root.findall("Objects/Object") if o.get("type") == SK}
    for obj in root.findall("ObjectData/Object"):
        if obj.get("name") not in sketches:
            continue
        links = obj.findall("Properties/Property[@name='ExternalGeometry']//Link")
        if any(link.get("obj") in sketches for link in links):
            return True
        p = obj.find("Properties/Property[@name='Placement']/PropertyPlacement")
        if p is not None and any(abs(x) > 1e-12 for x in coords(p, "Q0 Q1 Q2")):
            return True
    return False


def pose(ps):
    p = ps["Placement"].find("PropertyPlacement")
    origin = coords(p, "Px Py Pz")
    q = coords(p, "Q0 Q1 Q2 Q3")
    require(abs(math.hypot(*q) - 1) < 1e-8, "invalid attachment rotation")
    return list(origin), list(q)


def normal(q):
    x, y, z, w = q
    return [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]


def outline(ps):
    curves = []
    edges = []
    for g in ps["Geometry"].findall("GeometryList/Geometry"):
        if construction(g):
            continue
        tag = g.get("type", "").removeprefix("Part::Geom")
        e = g.find(tag)
        require(e is not None, "missing sketch curve")
        if tag in ("Circle", "Ellipse"):
            x, y, z = coords(e, "CenterX CenterY CenterZ")
            require(
                abs(z) < 1e-8 and abs(abs(_number(e.get("NormalZ"))) - 1) < 1e-8, "nonplanar conic"
            )
            if tag == "Circle":
                curves.append(["circle", x, y, _number(e.get("Radius"))])
            else:
                curves.append(["ellipse", x, y, *coords(e, "MajorRadius MinorRadius AngleXU")])
        else:
            edges.append(segment(e))
    if edges:
        for loop in chains(edges):
            curves.append(["loop", *[list(v) for v in loop]])
    require(curves, "empty attached profile")
    return curves


def number(ps, k, default="0"):
    return _number(_value(ps, k, "Float", default))


def integer(ps, k, default="0"):
    return int(_value(ps, k, "Integer", default))


def flag(ps, k):
    value = _value(ps, k, "Bool", "false").lower()
    require(value in ("true", "false", "1", "0"), "invalid feature flag")
    return value in ("true", "1")


def pattern(ps, kind, previous, seed):
    require("Overlap" not in ps, "legacy pattern with Overlap has unverified occurrence semantics")
    originals = ps["Originals"].find("LinkList")
    require(
        [v.get("value") for v in originals] == [previous]
        and seed["kind"] == "cut"
        and len(seed["curves"]) == 1
        and seed["curves"][0][0] == "circle",
        "expected one circular pocket seed",
    )
    require(
        integer(ps, "Mode") == integer(ps, "TransformMode") == 0
        and integer(ps, "Occurrences2", "1") == 1,
        "unsupported pattern mode",
    )
    link = ps["Direction" if kind == LINEAR else "Axis"].find("LinkSub")
    require(link.get("value") == seed["sketch"] and len(link) == 1, "expected seed sketch axis")
    axis = link[0].get("value")
    count = integer(ps, "Occurrences")
    require(2 <= count <= 64, "invalid pattern count")
    _, x, y, r = seed["curves"][0]
    result = []
    sign = -1 if flag(ps, "Reversed") else 1
    for i in range(1, count):
        if kind == LINEAR:
            require(axis in ("H_Axis", "V_Axis"), "unsupported linear axis")
            delta = sign * number(ps, "Length") * i / (count - 1)
            a, b = (x + delta, y) if axis == "H_Axis" else (x, y + delta)
        else:
            angle = number(ps, "Angle")
            require(axis == "N_Axis" and 0 < angle <= 360, "unsupported polar axis or extent")
            t = math.radians(sign * angle * i / (count if angle == 360 else count - 1))
            a, b = x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t)
        result.append(dict(seed, curves=[["circle", a, b, r]]))
    return result


def translate(root, *, snapshot=False):
    types = {k: v.get("type") for k, v in _indexed(root.findall("Objects/Object")).items()}
    data = _indexed(root.findall("ObjectData/Object"))
    require(
        types.keys() == data.keys()
        and len(types) <= 128
        and set(types.values()) <= OPS | AUX | {BODY, SK, PLANE},
        "unsupported attached Body history",
    )
    ps = {k: _indexed(v.findall("Properties/Property")) for k, v in data.items()}
    bodies = [k for k, t in types.items() if t == BODY]
    require(len(bodies) == 1, "expected one attached Body")
    body = bodies[0]
    bp = ps[body]
    check_pose(bp)
    require(not _value(bp, "BaseFeature", "Link", ""), "external Body base")
    members = [v.get("value") for v in bp["Group"].find("LinkList")]
    require(
        sorted(members) == sorted(k for k, t in types.items() if t in OPS | {SK, PLANE}),
        "ambiguous Body membership",
    )
    sequence = [n for n in members if types[n] in OPS]
    require(
        sequence
        and _value(bp, "Tip", "Link") == sequence[-1]
        and types[sequence[0]] in (PAD, SPHERE),
        "invalid attached Body tip",
    )
    params = {}
    steps = []
    previous = ""
    frames = {}
    used = set()
    for name in sequence:
        p = ps[name]
        t = types[name]
        if t not in (PAD, POCKET):
            check_pose(p)
        require(
            not flag(p, "Suppressed") and _value(p, "BaseFeature", "Link", "") == previous,
            "nonlinear or suppressed feature",
        )
        if t == SPHERE:
            require(
                not previous
                and [number(p, k) for k in ("Angle1", "Angle2", "Angle3")] == [-90, 90, 360],
                "expected full initial sphere",
            )
            key = name + "_Radius"
            params[key] = number(p, "Radius")
            steps.append(dict(kind="sphere", radius=key))
            for k in ("AttachmentSupport", "Support"):
                if k in p:
                    used.update(ref.get("obj") for ref in p[k].findall(".//Link"))
        elif t in (LINEAR, POLAR):
            require(types[previous] == POCKET, "unsupported pattern seed")
            steps.extend(pattern(p, t, previous, steps[-1]))
        else:
            link = p["Profile"].find("LinkSub")
            sk = link.get("value")
            require(
                not len(link)
                and types.get(sk) == SK
                and sk not in used
                and members.index(sk) < members.index(name),
                "invalid attached sketch link",
            )
            used.add(sk)
            sp = ps[sk]
            mode = integer(sp, "MapMode")
            links = [
                dict(ref.attrib)
                for k in ("AttachmentSupport", "Support")
                if k in sp
                for ref in sp[k].findall(".//Link")
            ]
            require(
                mode in (0, 5, 6) and all(ref.get("obj") in types for ref in links),
                "unsupported or unresolved attachment",
            )
            origin, q = pose(sp)
            feature_origin, feature_q = pose(p)
            if math.dist(feature_origin, origin) > 1e-10 or math.dist(feature_q, q) > 1e-12:
                check_pose(p)
            frames[sk] = dict(
                origin=origin,
                rotation=q,
                mode=mode,
                support=links,
                attachment_offset=dict(sp["AttachmentOffset"].find("PropertyPlacement").attrib)
                if "AttachmentOffset" in sp
                and sp["AttachmentOffset"].find("PropertyPlacement") is not None
                else None,
                geometry=[
                    dict(
                        type=g.get("type"),
                        construction=construction(g),
                        values=[
                            dict(e.attrib)
                            for e in g
                            if e.tag not in ("GeoExtensions", "Construction")
                        ],
                    )
                    for g in sp["Geometry"].findall("GeometryList/Geometry")
                ],
                constraints=[dict(c.attrib) for c in sp["Constraints"].findall(".//Constrain")],
                external=[dict(ref.attrib) for ref in sp["ExternalGeometry"].findall(".//Link")]
                if "ExternalGeometry" in sp
                else [],
            )
            require(
                not flag(p, "UseCustomVector")
                and _value(p, "AlongSketchNormal", "Bool", "true") in ("true", "1")
                and all(abs(number(p, k)) < 1e-8 for k in ("TaperAngle", "TaperAngle2", "Offset")),
                "unsupported angled or tapered extrusion",
            )
            through = integer(p, "Type") == 1 and t == POCKET
            require(
                (through or integer(p, "Type") == 0) and integer(p, "SideType") in (0, 2),
                "unsupported extrusion mode",
            )
            mid = integer(p, "SideType") == 2 or flag(p, "Midplane")
            shift = sk + "_NormalShift"
            params[shift] = 0.0
            length = None
            if not through:
                length = name + "_Length"
                params[length] = number(p, "Length")
            steps.append(
                dict(
                    kind="cut" if t == POCKET else "add",
                    sketch=sk,
                    curves=outline(sp),
                    origin=origin,
                    q=q,
                    shift=shift,
                    length=length,
                    mid=mid,
                    sign=-1 if flag(p, "Reversed") != (t == POCKET) else 1,
                )
            )
        previous = name
    require({n for n, t in types.items() if t == SK} <= used, "unused sketch")
    doc = _indexed(root.findall("Properties/Property"))
    info = dict(
        history_scope="profile_snapshot",
        terminal_member=bp["Shape"].find("Part").get("file"),
        source_recomputed=False,
        declared_license=_value(doc, "License", "String", ""),
        declared_license_url=_value(doc, "LicenseURL", "String", ""),
        attached_frames=frames,
        feature_order=sequence,
        datum_frames={name: pose(ps[name]) for name, t in types.items() if t == PLANE},
        expressions={
            n: [
                dict(e.attrib)
                for e in obj.findall("Properties/Property/ExpressionEngine/Expression")
            ]
            for n, obj in data.items()
        },
        scope="Saved sketch boundaries and attachment frames. Original sketch constraints, face tracking, pattern layout and expressions are frozen. Lengths and new normal shifts are editable.",
    )
    graph = dict(
        parameters=params,
        nodes=[dict(id="body", op="fc_planes", steps=steps)],
        final="body",
        metadata=info,
    )

    if not snapshot and len(steps) > 1 and any(f["external"] for f in frames.values()):
        from .live import recover

        try:
            return recover(graph, ps)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            info["solver_fallback"] = str(exc)
    return graph


def extent(steps):
    # A conservative bound for through-all cuts, recomputed from editable dimensions.
    extent = 1.0
    for s in steps:
        if s["kind"] in ("round", "bevel"):
            continue
        if s["kind"] == "sphere":
            extent += s["radius"]
            continue
        extent += math.hypot(*s["origin"]) + abs(s["shift"]) + (s["length"] or 0)
        for kind, *data in s["curves"]:
            if kind == "loop":
                extent += max(math.hypot(*v) for v in data) * 4
            else:
                extent += sum(map(abs, data))
    return 4 * extent


def resolve(node, params):
    from .design import expression, number

    if node.get("live"):
        from .live import validate

        validate(node, params)
        return dict(live=True, node=node, params=params)

    def scalar(x):
        return expression(x, params)[0]

    require(
        node["op"] == "fc_planes" and 1 <= len(node["steps"]) <= 192, "invalid attached history"
    )
    steps = []
    for i, s in enumerate(node["steps"]):
        if s["kind"] in ("round", "bevel"):
            require(
                i
                and number(s["size"]) > 0
                and 1 <= len(s["edges"]) <= 256
                and all(
                    len(e) == 6 and all(math.isfinite(number(v)) for v in e) for e in s["edges"]
                ),
                "invalid finish",
            )
            steps.append(s)
            continue
        if s["kind"] == "sphere":
            require(not i and scalar(s["radius"]) > 0, "invalid sphere")
            steps.append(dict(kind="sphere", radius=scalar(s["radius"])))
            continue
        require(
            s["kind"] in ("add", "cut")
            and (i or s["kind"] == "add")
            and s["sign"] in (-1, 1)
            and type(s["mid"]) is bool,
            "invalid attached operation",
        )
        origin = list(map(number, s["origin"]))
        q = list(map(number, s["q"]))
        require(
            len(origin) == 3 and len(q) == 4 and abs(math.hypot(*q) - 1) < 1e-8, "invalid frame"
        )
        length = None if s["length"] is None else scalar(s["length"])
        require(
            (length is None and s["kind"] == "cut") or (length is not None and length > 0),
            "invalid depth",
        )
        curves = s["curves"]
        require(1 <= len(curves) <= 128, "invalid curve count")
        for kind, *v in curves:
            if kind == "loop":
                require(
                    3 <= len(v) <= 257 and len(v[0]) == 2 and v[0] == v[-1][-2:], "open profile"
                )
                for point in v:
                    require(len(point) in (2, 4), "invalid line or arc")
                    for a in point:
                        number(a)
            else:
                require(
                    (kind == "circle" and len(v) == 3 and v[2] > 0)
                    or (kind == "ellipse" and len(v) == 5 and v[2] > v[3] > 0),
                    "invalid conic",
                )
                for a in v:
                    number(a)
        steps.append(dict(s, origin=origin, q=q, length=length, shift=scalar(s["shift"])))
    return dict(id=node["id"], op=node["op"], steps=steps)


def build(n):
    import cadquery as cq
    from cadquery.occ_impl.shapes import sortWiresByBuildOrder
    from OCP.gp import gp_Trsf, gp_Quaternion, gp_Vec

    if n.get("live"):
        from .live import solved

        n = solved(n["node"], n["params"])
    bound = extent(n["steps"])
    result = None
    for s in n["steps"]:
        if s["kind"] in ("round", "bevel"):
            from .legacy import match_edges
            from .geometry import _bounds

            (solid,) = result.Solids()
            edges = solid.Edges()
            selected = [
                edges[i] for i in match_edges(s["edges"], _bounds(solid), map(_bounds, edges))
            ]
            result = (
                solid.fillet(s["size"], selected)
                if s["kind"] == "round"
                else solid.chamfer(s["size"], None, selected)
            ).clean()
            continue
        if s["kind"] == "sphere":
            result = cq.Solid.makeSphere(s["radius"], angleDegrees1=-90)
            continue
        wires = []
        for kind, *v in s["curves"]:
            if kind == "loop":
                edges = []
                start = (*v[0], 0)
                for item in v[1:]:
                    end = (*item[-2:], 0)
                    edges.append(
                        cq.Edge.makeLine(start, end)
                        if len(item) == 2
                        else cq.Edge.makeThreePointArc(start, (*item[:2], 0), end)
                    )
                    start = end
            elif kind == "circle":
                edges = [cq.Edge.makeCircle(v[2], (*v[:2], 0))]
            else:
                edges = [
                    cq.Edge.makeEllipse(
                        v[2], v[3], (*v[:2], 0), xdir=(math.cos(v[4]), math.sin(v[4]), 0)
                    )
                ]
            wires.append(cq.Wire.assembleEdges(edges))
        length = s["length"] or bound
        start = s["shift"] - (length / 2 if s["mid"] else 0)
        dz = length if s["mid"] else length * s["sign"]
        tr = gp_Trsf()
        tr.SetRotation(gp_Quaternion(*s["q"]))
        tr.SetTranslationPart(gp_Vec(*(a + b * start for a, b in zip(s["origin"], normal(s["q"])))))
        for outer, *inner in sortWiresByBuildOrder(wires):
            tool = cq.Solid.extrudeLinear(outer, inner, (0, 0, dz)).moved(cq.Location(tr))
            result = (
                tool
                if result is None
                else result.cut(tool)
                if s["kind"] == "cut"
                else result.fuse(tool)
            )
        result = result.clean()
    return result
