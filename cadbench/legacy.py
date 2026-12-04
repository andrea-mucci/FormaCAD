"""Recover unbranched classic PartDesign chains and map saved finish selections."""

import math
from pathlib import Path
import re
import tempfile

from .fc_planes import POCKET, flag, integer, number, outline, pose, normal
from .import_fc import IDENT, MIB, _indexed, _read, _value
from .turning import AUX, BODY, PAD, SK, check_pose, require

FINISH = {"PartDesign::Fillet": "round", "PartDesign::Chamfer": "bevel"}
OPS = {PAD, POCKET, *FINISH}
EXTRAS = AUX | {BODY, SK, "App::Part", "Spreadsheet::Sheet"}


def candidate(types):
    return PAD in types and types <= OPS | EXTRAS


def signature(box, edge):
    """Use a dimensionless edge envelope in the current stock frame."""
    return [(v - box[i % 3]) / (box[i % 3 + 3] - box[i % 3]) for i, v in enumerate(edge)]


def match_edges(signatures, box, edges):
    available = [signature(box, e) for e in edges]
    chosen = []
    for wanted in signatures:
        distances = sorted((math.dist(wanted, actual), i) for i, actual in enumerate(available))
        require(
            distances
            and distances[0][0] < 0.05
            and (len(distances) == 1 or distances[1][0] > max(1e-7, 2 * distances[0][0])),
            "ambiguous or missing finish edge",
        )
        i = distances[0][1]
        require(i not in chosen, "duplicate finish edge")
        chosen.append(i)
    return chosen


def measured_depth(archive, feature, sketch, sign):
    """Freeze an up-to-first pocket at its stored cutting tool's axial span."""
    import cadquery as cq
    from OCP.gp import gp_Trsf, gp_Quaternion, gp_Vec
    from .geometry import _bounds

    def frame(ps):
        xyz, q = pose(ps)
        tr = gp_Trsf()
        tr.SetRotation(gp_Quaternion(*q))
        tr.SetTranslationPart(gp_Vec(*xyz))
        return cq.Location(tr)

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "tool.brep"
        path.write_bytes(
            _read(archive, feature["AddSubShape"].find("Part").attrib["file"], 32 * MIB)
        )
        tool = cq.Shape.importBrep(str(path)).moved(frame(sketch).inverse * frame(feature))
    require(tool.isValid() and tool.Solids(), "missing saved cutting tool")
    lo, hi = _bounds(tool)[2::3]
    start, end = sorted([sign * lo, sign * hi])
    require(abs(start) < 1e-6 and end > 1e-6, "unsupported up-to-first tool extent")
    return end


def finish(archive, base, p, t):
    import cadquery as cq
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.TopTools import TopTools_IndexedMapOfShape
    from OCP.BRep import BRep_Tool
    from .geometry import _bounds

    require(
        not flag(p, "UseAllEdges") and integer(p, "ChamferType") == 0,
        "unsupported variable or asymmetric finish",
    )
    refs = [x.attrib["value"] for x in p["Base"].find("LinkSub")]
    require(0 < len(refs) <= 128, "missing or excessive finish selection")
    # Only the predecessor is consulted for its selected subelement envelopes.
    # The saved terminal solid stays separate for the independent comparison.
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "predecessor.brep"
        file.write_bytes(_read(archive, base["Shape"].find("Part").attrib["file"], 32 * MIB))
        shape = cq.Shape.importBrep(str(file))
    require(shape.isValid() and len(shape.Solids()) == 1, "invalid finish predecessor")
    maps = {}
    for kind, typ in [("Edge", TopAbs_EDGE), ("Face", TopAbs_FACE)]:
        maps[kind] = TopTools_IndexedMapOfShape()
        TopExp.MapShapes_s(shape.wrapped, typ, maps[kind])
    selected = {}
    for ref in refs:
        m = re.fullmatch(r"(Edge|Face)([1-9][0-9]{0,5})", ref)
        require(m is not None, "unsupported finish subelement")
        kind, idx = m.group(1), int(m.group(2))
        require(idx <= maps[kind].Extent(), "missing finish subelement")
        obj = cq.Shape.cast(maps[kind].FindKey(idx))
        if kind == "Edge":
            selected[idx] = obj
        else:
            for edge in obj.Edges():
                if not BRep_Tool.IsClosed_s(edge.wrapped, obj.wrapped):
                    selected[maps["Edge"].FindIndex(edge.wrapped)] = edge
    box = _bounds(shape)
    require(all(box[i + 3] > box[i] for i in range(3)), "degenerate finish predecessor")
    return dict(
        kind=FINISH[t],
        size=number(p, "Radius" if FINISH[t] == "round" else "Size"),
        edges=[signature(box, _bounds(e)) for e in selected.values()],
        source_selection=refs,
    )


def cap_motion(archive, predecessor, sketch, links, previous, steps, params):
    """Track a planar end of one fixed-direction Pad through intervening cuts.

    Only accept the actual linked face, with outward orientation and zero
    attachment offset. A coincident saved sketch by itself is insufficient.
    """
    if (
        not steps
        or any(s["kind"] != "cut" for s in steps[1:])
        or integer(sketch, "MapMode") != 5
        or flag(sketch, "MapReversed")
        or len(links) != 1
        or links[0].get("obj") != previous
    ):
        return None
    m = re.fullmatch(r"Face([1-9][0-9]{0,5})", links[0].get("sub", ""))
    pad = steps[0]
    if not m or pad["mid"] or pad["length"] not in params or pad["shift"] not in params:
        return None
    if "AttachmentOffset" in sketch:
        off, rot = pose({"Placement": sketch["AttachmentOffset"]})
        if math.hypot(*off) > 1e-8 or math.hypot(*rot[:3]) > 1e-9:
            return None
    if any(
        e.get("path", "").startswith(("Placement", "AttachmentOffset"))
        for e in (
            sketch["ExpressionEngine"].iter("Expression") if "ExpressionEngine" in sketch else []
        )
    ):
        return None
    origin, q = pose(sketch)
    axis = [pad["sign"] * x for x in normal(pad["q"])]
    n = normal(q)
    direction = 1 if math.dist(n, axis) < 1e-8 else -1
    if math.dist(n, [direction * x for x in axis]) > 1e-8:
        return None
    height = params[pad["length"]]
    level = height if direction == 1 else 0.0

    def at_level(point):
        return abs(sum((a - b) * v for a, b, v in zip(point, pad["origin"], axis)) - level) < 1e-6

    if not at_level(origin):
        return None

    import cadquery as cq
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopTools import TopTools_IndexedMapOfShape

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "support.brep"
        path.write_bytes(_read(archive, predecessor["Shape"].find("Part").attrib["file"], 32 * MIB))
        shape = cq.Shape.importBrep(str(path))
    if not shape.isValid() or len(shape.Solids()) != 1:
        return None
    faces = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape.wrapped, TopAbs_FACE, faces)
    index = int(m.group(1))
    if index > faces.Extent():
        return None
    face = cq.Shape.cast(faces.FindKey(index))
    if (
        face.geomType() != "PLANE"
        or not at_level(face.Center().toTuple())
        or math.dist(n, face.normalAt().toTuple()) > 1e-8
    ):
        return None
    motion = f"({direction * pad['sign']})*{pad['shift']}"
    if direction == 1:
        motion += f"+({pad['length']}-{height!r})"
    return motion


def translate(root, archive):
    types = {k: v.attrib["type"] for k, v in _indexed(root.findall("Objects/Object")).items()}
    ps = {
        n: _indexed(o.findall("Properties/Property"))
        for n, o in _indexed(root.findall("ObjectData/Object")).items()
    }
    require(
        types.keys() == ps.keys()
        and len(types) <= 128
        and candidate(set(types.values()))
        and all(IDENT.fullmatch(n) for n in types),
        "unsupported classic history",
    )

    def names(t):
        return [k for k, v in types.items() if v == t]

    require(len(names(BODY)) <= 1 and len(names("App::Part")) <= 1, "multiple component containers")
    for part in names("App::Part"):
        check_pose(ps[part])
    modern = bool(names(BODY))
    features = {k for k, v in types.items() if v in OPS}
    profiles = {}
    supports = {}
    parent = {}
    for n in features:
        p, t = ps[n], types[n]
        require(not flag(p, "Suppressed"), "suppressed feature")
        if t in FINISH:
            prev = p["Base"].find("LinkSub").attrib["value"]
        else:
            if "Profile" in p:
                link = p["Profile"].find("LinkSub")
                require(link is not None and len(link) == 0, "partial profile")
                sk = link.attrib["value"]
            else:
                sk = _value(p, "Sketch", "Link")
            require(types.get(sk) == SK and sk not in profiles.values(), "missing or reused sketch")
            profiles[n] = sk
            sp = ps[sk]
            support = sp.get("AttachmentSupport", sp.get("Support"))
            links = (
                []
                if support is None
                else [dict(x.attrib) for x in support.iter() if x.tag in ("Link", "LinkSub")]
            )
            supports[sk] = links
            targets = {x.get("obj", x.get("value")) for x in links} - {""}
            require(
                targets <= set(types) and len(targets) <= 1,
                "unresolved or multiple sketch supports",
            )
            prev = next(iter(targets), "")
            if modern:
                prev = _value(p, "BaseFeature", "Link", "")
        if modern:
            require(_value(p, "BaseFeature", "Link", "") == prev, "inconsistent base feature")
        parent[n] = prev
    require(set(profiles.values()) == set(names(SK)), "unused sketch")
    sequence = []
    while len(sequence) < len(features):
        prev = sequence[-1] if sequence else ""
        following = [n for n in features if parent[n] == prev]
        require(
            len(following) == 1 and following[0] not in sequence,
            "branched, disconnected or cyclic history",
        )
        sequence.append(following[0])
    require(types[sequence[0]] == PAD, "initial feature must be Pad")
    terminal = ps[sequence[-1]]
    if modern:
        terminal = ps[names(BODY)[0]]
        check_pose(terminal)
        group = [v.get("value") for v in terminal["Group"].find("LinkList")]
        require(
            not _value(terminal, "BaseFeature", "Link", "")
            and _value(terminal, "Tip", "Link") == sequence[-1]
            and [n for n in group if n in features] == sequence
            and set(group) == features | set(names(SK)),
            "incomplete Body chain",
        )
    steps = []
    params = {}
    frames = {}
    for n in sequence:
        p, t = ps[n], types[n]
        if t in FINISH:
            steps.append(finish(archive, ps[parent[n]], p, t))
            continue
        sk = profiles[n]
        sp = ps[sk]
        origin, q = pose(sp)
        require(
            not flag(p, "UseCustomVector")
            and (
                _value(p, "AlongSketchNormal", "Bool", "true") in ("true", "1")
                or math.dist(
                    normal(q),
                    [
                        float(p["Direction"].find("PropertyVector").attrib["value" + k])
                        for k in "XYZ"
                    ],
                )
                < 1e-7
            )
            and all(abs(number(p, k)) < 1e-8 for k in ("TaperAngle", "TaperAngle2", "Offset")),
            "angled, tapered or offset extrusion",
        )
        mode = integer(p, "Type")
        through = t == POCKET and mode == 1
        measured = t == POCKET and mode == 2 and modern
        two = t == PAD and mode == 4
        mid = integer(p, "SideType") == 2 or flag(p, "Midplane")
        require(
            (through or mode == 0 or two or measured)
            and integer(p, "SideType") in (0, 2)
            and not (mid and (two or measured)),
            "unsupported extrusion mode",
        )
        for g in sp["Geometry"].findall("GeometryList/Geometry"):
            arc = g.find("ArcOfCircle")
            if arc is not None:
                arc.attrib.setdefault("AngleXU", "0")
        shift = sk + "_NormalShift"
        params[shift] = 0.0
        length = None
        if not through:
            length = n + "_Length"
            params[length] = number(p, "Length")
        sign = -1 if flag(p, "Reversed") != (t == POCKET) else 1
        if measured:
            length = n + "_SavedDepth"
            del params[n + "_Length"]
            params[length] = measured_depth(archive, p, sp, sign)
        offset = shift
        if two:
            back = n + "_Length2"
            params[back] = number(p, "Length2")
            require(params[back] > 0 and params[length] > 0, "invalid two-sided depths")
            offset = f"{shift}-({sign})*{back}"
            length = f"{length}+{back}"
        motion = None
        if modern and t == POCKET:
            motion = cap_motion(archive, ps[parent[n]], sp, supports[sk], parent[n], steps, params)
            if motion:
                offset = f"({offset})+({motion})"
        curves = outline(sp)
        steps.append(
            dict(
                kind="cut" if t == POCKET else "add",
                sketch=sk,
                curves=curves,
                origin=origin,
                q=q,
                shift=offset,
                length=length,
                mid=mid,
                sign=sign,
            )
        )
        frames[sk] = dict(
            support=supports[sk],
            tracked_cap_motion=motion,
            constraints=[dict(c.attrib) for c in sp["Constraints"].findall(".//Constrain")]
            if "Constraints" in sp
            else [],
        )
    doc = _indexed(root.findall("Properties/Property"))
    info = dict(
        history_scope="profile_snapshot",
        source_recomputed=False,
        classic_chain=not modern,
        feature_order=sequence,
        attached_frames=frames,
        terminal_member=terminal["Shape"].find("Part").attrib["file"],
        declared_license=_value(doc, "License", "String", ""),
        declared_license_url=_value(doc, "LicenseURL", "String", ""),
        expressions={
            n: [dict(e.attrib) for e in p["ExpressionEngine"].findall(".//Expression")]
            for n, p in ps.items()
            if "ExpressionEngine" in p
        },
        scope="Saved sketch frames and outlines. Depth and normal shift are editable. Only recorded planar cap motions track the first Pad. Other attachments, original constraints, spreadsheet expressions and finish sizes are frozen.",
    )
    return dict(
        parameters=params,
        nodes=[dict(id="body", op="fc_planes", steps=steps)],
        final="body",
        metadata=info,
    )
