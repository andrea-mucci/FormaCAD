"""Read saved analytic profiles. Never claim to have solved their original constraints."""

import math

from .import_fc import _indexed, _number, _value

EPS = 1e-7
REV = "PartDesign::Revolution"
PAD = "PartDesign::Pad"
BODY = "PartDesign::Body"
SK = "Sketcher::SketchObject"
BAG = "App::FeaturePython"
AUX = {"App::Origin", "App::Line", "App::Plane", "App::Point"}


def require(test, message):
    if not test:
        raise ValueError(message)


def same(a, b):
    return len(a) == len(b) and all(abs(x - y) < EPS for x, y in zip(a, b))


def coords(element, keys):
    require(element is not None, "missing profile vector")
    return tuple(_number(element.attrib[k]) for k in keys.split())


def check_pose(ps, xz=False):
    p = ps["Placement"].find("PropertyPlacement")
    require(p is not None and same(coords(p, "Px Py Pz"), (0, 0, 0)), "profile origin displaced")
    q = coords(p, "Q0 Q1 Q2 Q3")
    target = (math.sqrt(0.5), 0, 0, math.sqrt(0.5)) if xz else (0, 0, 0, 1)
    require(same(q, target) or same(q, tuple(-x for x in target)), "unsupported profile rotation")


def construction(g):
    ext = g.find("GeoExtensions/GeoExtension[@type='Sketcher::SketchGeometryExtension']")
    flag = None if ext is None else bool(int(ext.get("geometryModeFlags", "0"), 2) & 2)
    explicit = g.find("Construction")
    if explicit is None:
        return bool(flag)
    value = explicit.get("value")
    require(value in ("0", "1", "false", "true"), "invalid construction flag")
    val = value in ("1", "true")
    require(flag is None or flag == val, "conflicting construction flags")
    return val


def segment(g):
    if g.tag == "LineSegment":
        require(same(coords(g, "StartZ EndZ"), (0, 0)), "nonplanar edge")
        return coords(g, "StartX StartY"), (), coords(g, "EndX EndY")
    require(g.tag == "ArcOfCircle", "unsupported profile edge")
    x, y, z = coords(g, "CenterX CenterY CenterZ")
    normal = coords(g, "NormalX NormalY NormalZ")
    require(
        abs(z) < EPS and same(normal[:2], (0, 0)) and abs(abs(normal[2]) - 1) < EPS, "nonplanar arc"
    )
    r, start, end, angle = coords(g, "Radius StartAngle EndAngle AngleXU")
    require(r > EPS and 0 < end - start < math.tau, "invalid arc extent")

    def at(t):
        theta = angle + normal[2] * t
        return x + r * math.cos(theta), y + r * math.sin(theta)

    return at(start), at((start + end) / 2), at(end)


def chains(edges):
    """Join by endpoint, allowing reversed edges. Reject ambiguous or dangling vertices."""
    pending = list(edges)
    require(1 <= len(pending) <= 128, "invalid profile size")
    for edge in pending:
        require(not same(edge[0], edge[2]), "degenerate profile segment")
        for point in (edge[0], edge[2]):
            require(
                sum(same(point, end) for e in pending for end in (e[0], e[2])) == 2,
                "open or branching profile",
            )
    result = []
    while pending:
        a, m, b = pending.pop()
        loop = [a, m + b]
        while not same(a, b):
            for i, (c, mid, d) in enumerate(pending):
                if same(b, c) or same(b, d):
                    pending.pop(i)
                    b = d if same(b, c) else c
                    loop.append(mid + b)
                    break
            else:
                raise ValueError("unclosed profile")
        loop[-1] = loop[-1][:-2] + a
        result.append(loop)

    # The outer contour must enclose the coordinate span of the inner contours.
    def span(loop):
        pts = [p[i : i + 2] for p in loop for i in range(0, len(p), 2)]
        return math.prod(max(v) - min(v) for v in zip(*pts))

    result.sort(key=span, reverse=True)
    return result


def translate(root):
    decl = _indexed(root.findall("Objects/Object"))
    data = _indexed(root.findall("ObjectData/Object"))
    require(
        decl.keys() == data.keys() and len(data) <= 128, "inconsistent analytic profile history"
    )
    types = {name: n.attrib["type"] for name, n in decl.items()}
    require(
        set(types.values()) <= AUX | {REV, PAD, BODY, SK, BAG},
        "unsupported analytic history objects",
    )

    def one(kinds):
        names = [n for n, t in types.items() if t in kinds]
        require(
            len(names) == 1,
            "expected one Body, one sketch and one terminal extrusion or revolution",
        )
        return names[0]

    body, sk, feature = one({BODY}), one({SK}), one({REV, PAD})
    rev = types[feature] == REV
    props = {n: _indexed(v.findall("Properties/Property")) for n, v in data.items()}
    bp, sp, fp = props[body], props[sk], props[feature]
    require(
        _value(bp, "Tip", "Link") == feature and not _value(bp, "BaseFeature", "Link", ""),
        "unexpected Body tip or base",
    )
    group = bp["Group"].find("LinkList")
    require(
        group is not None
        and len(group) == int(group.get("count", "-1"))
        and all(e.tag == "Link" for e in group),
        "invalid Body group",
    )
    members = [e.attrib["value"] for e in group]
    require(
        sorted(members) == sorted(n for n, t in types.items() if t not in AUX | {BODY})
        and members.index(sk) < members.index(feature),
        "ambiguous Body members",
    )
    check_pose(bp)
    check_pose(sp, rev)
    check_pose(fp, rev)
    link = fp["Profile"].find("LinkSub")
    require(
        link is not None and link.get("value") == sk and not len(link), "expected entire profile"
    )
    require(not _value(fp, "BaseFeature", "Link", ""), "unexpected base feature")
    require(
        all(
            _value(fp, k, "Bool", "false") == "false"
            for k in ("Suppressed", "Midplane", "UseCustomVector")
        ),
        "unsupported sweep settings",
    )
    require(
        all(_value(fp, k, "Integer", "0") == "0" for k in ("Type", "SideType")),
        "unsupported sweep type",
    )
    require(
        "ExternalGeometry" not in sp or not sp["ExternalGeometry"].findall(".//Link"),
        "external geometry",
    )
    require(
        all(
            not p.get("type", "").startswith("App::PropertyXLink")
            for ps in props.values()
            for p in ps.values()
        ),
        "external link",
    )
    support = [
        e for k in ("Support", "AttachmentSupport") if k in sp for e in sp[k].findall(".//Link")
    ]
    mode = int(_value(sp, "MapMode", "Integer", "0"))
    plane = "XZ" if rev else "XY"
    require(
        (mode == 0 and not support)
        or (
            mode == 5
            and len(support) == 1
            and support[0].get("obj", "").startswith(plane + "_Plane")
            and not support[0].get("sub")
            and types.get(support[0].get("obj")) == "App::Plane"
        ),
        "unsupported profile attachment",
    )
    for name, t in types.items():
        if t == BAG:
            proxy = props[name]["Proxy"].find("Python")
            require(
                proxy is not None
                and proxy.get("class") == "PropertyBag"
                and proxy.get("module") == "Path.Base.PropertyBag",
                "unsupported Python feature",
            )
    geometry = sp["Geometry"].find("GeometryList")
    require(
        geometry is not None
        and 1 <= len(geometry) <= 256
        and int(geometry.get("count")) == len(geometry),
        "invalid profile geometry count",
    )
    edges = []
    collapsed = []
    evidence = []
    for g in geometry:
        kind = {
            "Part::GeomLineSegment": "LineSegment",
            "Part::GeomArcOfCircle": "ArcOfCircle",
            "Part::GeomPoint": "GeomPoint",
        }.get(g.get("type"))
        require(kind is not None and g.find(kind) is not None, "unsupported profile geometry")
        raw = g.find(kind)
        aux = construction(g) or kind == "GeomPoint"
        evidence.append(dict(kind=kind, construction=aux, values=dict(raw.attrib)))
        if not aux:
            edge = segment(raw)
            if kind == "LineSegment" and math.dist(edge[0], edge[2]) < 1e-10:
                collapsed.append(edge[0])
                evidence[-1]["handling"] = "sub-1e-10 mm collapsed segment at a retained vertex"
            else:
                edges.append(edge)
    require(
        all(any(same(p, e[0]) or same(p, e[2]) for e in edges) for p in collapsed),
        "isolated collapsed segment",
    )
    loops = chains(edges)

    def scale(v):
        return 0 if abs(v) < 1e-11 else f"({v:.15g}) * ProfileScale"

    symbolic = [[[scale(v) for v in p] for p in loop] for loop in loops]
    params = {"ProfileScale": 1.0}
    guards = [
        dict(type="positive", expression="ProfileScale", reason="profile scale must stay positive")
    ]
    reversed_ = _value(fp, "Reversed", "Bool", "false") == "true"
    if rev:
        ref = fp["ReferenceAxis"].find("LinkSub")
        require(
            ref is not None
            and ref.get("value") == sk
            and [s.get("value") for s in ref.findall("Sub")] == ["V_Axis"],
            "expected vertical sketch axis",
        )
        require(
            same(coords(fp["Axis"].find("PropertyVector"), "valueX valueY valueZ"), (0, 0, 1))
            and same(coords(fp["Base"].find("PropertyVector"), "valueX valueY valueZ"), (0, 0, 0)),
            "unexpected axis",
        )
        require(
            abs(_number(_value(fp, "Angle", "Float")) - 360) < EPS,
            "only full source revolutions supported",
        )
        require(
            len(loops) == 1 and all(v >= -EPS for p in loops[0] for v in p[::2]),
            "expected nonnegative radial profile",
        )
        params["SweepDegrees"] = 360.0
        node = dict(id=feature, op="revolve", plane=plane, loops=symbolic, angle="SweepDegrees")
    else:
        require(
            all(
                abs(_number(_value(fp, k, "Float", "0"))) < EPS
                for k in ("TaperAngle", "TaperAngle2", "Offset")
            ),
            "unsupported pad taper or offset",
        )
        require(not reversed_, "unsupported reversed curved pad")
        params["Pad_Length"] = _number(_value(fp, "Length", "Float"))
        node = dict(id=feature, op="extrude", loops=symbolic, z=0, h="Pad_Length")
    saved = bp["Shape"].find("Part")
    require(
        saved is not None and saved.get("file", "").lower().endswith((".brp", ".brep")),
        "missing saved Body shape",
    )
    doc = _indexed(root.findall("Properties/Property"))
    metadata = dict(
        history_scope="profile_snapshot",
        terminal_member=saved.attrib["file"],
        source_recomputed=False,
        program_version=root.get("ProgramVersion"),
        declared_license=_value(doc, "License", "String", ""),
        declared_license_url=_value(doc, "LicenseURL", "String", ""),
        body=body,
        sketch=sk,
        feature=feature,
        source_reversed=reversed_,
        geometry=evidence,
        guards=guards,
        saved_numeric_properties={
            n: {
                k: _number(p.find("Float").attrib["value"])
                for k, p in props[n].items()
                if p.find("Float") is not None
            }
            for n, t in types.items()
            if t == BAG
        },
        constraints=[dict(c.attrib) for c in sp["Constraints"].findall(".//Constrain")],
        expressions={
            n: [
                dict(e.attrib)
                for e in obj.findall("Properties/Property/ExpressionEngine/Expression")
            ]
            for n, obj in data.items()
            if obj.findall("Properties/Property/ExpressionEngine/Expression")
        },
        scope="Saved line and circular arc geometry. Original solver dependencies are frozen. ProfileScale is a new uniform multiplier of sketch coordinates. SweepDegrees uses positive Z independent of the original full-turn direction. Pad_Length controls extrusion depth.",
    )
    return dict(parameters=params, nodes=[node], final=feature, metadata=metadata)
