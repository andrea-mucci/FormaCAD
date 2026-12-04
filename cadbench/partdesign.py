"""Static single-Body linear Pad/Pocket history with planar sketch constraints."""

import keyword
from . import feature_patterns as patterns

from .design import expression
from .import_fc import IDENT, _indexed, _number, _value, _expression
from .sketch import TOL, profile, require

BODY = "PartDesign::Body"
SK = "Sketcher::SketchObject"
PAD = "PartDesign::Pad"
POCKET = "PartDesign::Pocket"
VAR = "App::VarSet"
AUX = {"App::Origin", "App::Line", "App::Plane", "App::Point"}


def flag(ps, key, default=False):
    value = _value(ps, key, "Bool", str(default)).lower()
    require(value in ("true", "false", "1", "0"), f"invalid flag {key}")
    return value in ("true", "1")


def placement(ps):
    p = ps["Placement"].find("PropertyPlacement")
    require(p is not None, "missing PartDesign placement")
    q = [_number(p.attrib[f"Q{i}"]) for i in range(4)]
    require(
        max(map(abs, q[:3])) < 1e-12 and abs(abs(q[3]) - 1) < 1e-12, "rotated PartDesign placement"
    )
    return {axis: _number(p.attrib["P" + axis]) for axis in "xyz"}


def translate(root):
    decl = _indexed(root.findall("Objects/Object"))
    data = _indexed(root.findall("ObjectData/Object"))
    types = {k: d.attrib["type"] for k, d in decl.items()}
    unsupported = set(types.values()) - AUX - {BODY, SK, PAD, POCKET, VAR} - patterns.LINKS.keys()
    require(not unsupported, f"unsupported PartDesign objects: {sorted(unsupported)}")
    bodies = [k for k, v in types.items() if v == BODY]
    require(len(bodies) == 1, "expected one PartDesign Body")
    body = bodies[0]
    properties = {k: _indexed(d.findall("Properties/Property")) for k, d in data.items()}
    metadata, variables, expressions, params = {}, {}, {}, {}
    for name, ps in properties.items():
        require(IDENT.fullmatch(name) and not keyword.iskeyword(name), "unsupported object name")
        require(
            not any(
                "PropertyXLink" in p.get("type", "") or "PropertyPythonObject" in p.get("type", "")
                for p in ps.values()
            ),
            "external or Python property",
        )
        links = {
            **patterns.LINKS,
            BODY: {"BaseFeature", "Origin", "Group", "Tip"},
            SK: {"Support", "AttachmentSupport"},
            PAD: {"Profile", "BaseFeature", "ReferenceAxis"},
            POCKET: {"Profile", "BaseFeature", "ReferenceAxis"},
        }
        if types[name] not in AUX:
            for key, prop in ps.items():
                if "PropertyLink" in prop.get("type", "") and key not in links.get(
                    types[name], set()
                ):
                    require(
                        not any(
                            len(e) or e.get("value") or e.get("obj") or int(e.get("count", "0"))
                            for e in prop
                        ),
                        f"unsupported linked property {name}.{key}",
                    )
        expr = expressions[name] = {}
        for e in data[name].findall("Properties/Property/ExpressionEngine/Expression"):
            path = e.attrib["path"].removeprefix(".")
            require(path not in expr, "duplicate expression target")
            expr[path] = e.attrib["expression"]
        metadata[name] = dict(
            type=types[name],
            source_id=decl[name].get("id"),
            label=_value(ps, "Label", "String", name),
            expressions=dict(expr),
        )
        if types[name] in AUX | {BODY, VAR}:
            require(not expr, "unsupported driven body, datum or VarSet")
        if types[name] == VAR:
            for key, p in ps.items():
                if p.get("type") in {
                    "App::PropertyLength",
                    "App::PropertyDistance",
                    "App::PropertyFloat",
                    "App::PropertyFloatConstraint",
                    "App::PropertyInteger",
                }:
                    require(
                        IDENT.fullmatch(key)
                        and not keyword.iskeyword(key)
                        and all(v[0] != key for v in variables.values()),
                        "ambiguous or unsupported VarSet parameter",
                    )
                    tag = "Integer" if p.get("type") == "App::PropertyInteger" else "Float"
                    variables[name + "." + key] = (key, _number(_value(ps, key, tag)))
    reserved = {v[0] for v in variables.values()}

    def driven(name, paths, value, default=None):
        expr = expressions[name]
        keys = [k for k in paths if k in expr]
        require(len(keys) <= 1, "ambiguous expression target")
        if keys:
            text = _expression(expr.pop(keys[0]), variables, params)
            require(
                abs(expression(text, params)[0] - value) < TOL,
                "stored dimension disagrees with expression",
            )
            return text
        if default is None:
            return repr(value)
        require(default not in params and default not in reserved, "duplicate generated parameter")
        params[default] = value
        return default

    body_props = properties[body]
    require(
        not any(placement(body_props).values())
        and not _value(body_props, "BaseFeature", "Link", ""),
        "unsupported Body transform or base",
    )
    group = body_props["Group"].find("LinkList")
    require(group is not None, "missing Body group")
    members = [e.attrib["value"] for e in group.findall("Link")]
    expected = {n for n, t in types.items() if t in {PAD, POCKET, SK} or t in patterns.LINKS}
    require(
        set(members) == expected and len(members) == len(expected) == int(group.get("count", "-1")),
        "ambiguous Body group",
    )
    tip = _value(body_props, "Tip", "Link")
    sequence = [n for n in members if types[n] in {PAD, POCKET} or types[n] in patterns.LINKS]
    require(
        sequence and sequence[-1] == tip and types[sequence[0]] == PAD,
        "invalid Body tip or first feature",
    )
    sketches = {}
    features = []
    guards = []
    nodes = []
    previous = ""
    final = None
    for name in sequence:
        ps = properties[name]
        pocket = types[name] == POCKET
        placement(ps)  # Reject rotated feature frames. Sketch placement controls its profile.
        require(_value(ps, "BaseFeature", "Link", "") == previous, "nonlinear PartDesign chain")
        if types[name] in patterns.LINKS:
            require(not any(placement(ps).values()), "transformed pattern or finish")
            final = patterns.extend(
                name,
                types[name],
                ps,
                previous,
                features,
                sketches,
                nodes,
                final,
                driven,
                expressions,
                flag,
                guards,
            )
            previous = name
            continue
        require(
            not flag(ps, "Suppressed")
            and not flag(ps, "UseCustomVector")
            and flag(ps, "AlongSketchNormal", True),
            "suppressed or non-normal extrusion",
        )
        require(
            int(_value(ps, "Type", "Integer")) == 0, "only dimension-length Pad/Pocket supported"
        )
        side = int(_value(ps, "SideType", "Integer", "0"))
        require(side in (0, 2), "unsupported second extrusion side")
        for key in ("TaperAngle", "TaperAngle2", "Offset"):
            require(abs(_number(_value(ps, key, "Float", "0"))) < TOL, f"unsupported {key}")
        link = ps["Profile"].find("LinkSub")
        require(
            link is not None and not len(link) and int(link.get("count", "0")) == 0,
            "expected whole sketch",
        )
        sk = link.attrib["value"]
        if "ReferenceAxis" in ps:
            axis = ps["ReferenceAxis"].find("LinkSub")
            require(
                axis is not None
                and (
                    (not axis.get("value") and not len(axis))
                    or (axis.get("value") == sk and [e.get("value") for e in axis] == ["N_Axis"])
                ),
                "unsupported extrusion axis",
            )
        require(
            types.get(sk) == SK and sk not in sketches and members.index(sk) < members.index(name),
            "unresolved or shared sketch",
        )
        sp = properties[sk]
        if "ExternalGeometry" in sp:
            require(not sp["ExternalGeometry"].findall(".//Link"), "external sketch geometry")
        mode = int(_value(sp, "MapMode", "Integer", "0"))
        supports = [
            child
            for k in ("Support", "AttachmentSupport")
            if k in sp
            for child in sp[k].findall(".//Link")
        ]
        require(
            (mode == 0 and not supports)
            or (
                mode == 5
                and len(supports) == 1
                and types.get(supports[0].get("obj")) == "App::Plane"
                and supports[0].get("obj", "").startswith("XY_Plane")
                and not supports[0].get("sub")
            ),
            "unsupported sketch attachment",
        )
        location = placement(sp)
        xyz = {k: driven(sk, ["Placement.Base." + k], v) for k, v in location.items()}

        def driver(i, label, value):
            paths = [f"Constraints[{i}]"]
            if label:
                paths.append("Constraints." + label)
            return driven(sk, paths, value, f"{sk}_C{i}")

        loops, info = profile(sp, driver, params)
        # A profile's inner loops must remain strictly contained and disjoint
        # after an edit. These checks operate in the sketch's local XY frame.
        guard = []
        for shape in loops:
            x, y = shape["x"], shape["y"]
            if shape["op"] == "box":
                a, b = f"({shape['w']})/2", f"({shape['d']})/2"
                guard.append(["rect", f"({x})+({a})", f"({y})+({b})", a, b])
            else:
                guard.append(["circle", x, y, shape["r"], shape["r"]])
        guards.append(dict(type="nested", profiles=guard))
        info.update(translation_mm=location, translation_expressions=xyz, map_mode=mode)
        sketches[sk] = info
        length = driven(name, ["Length"], _number(_value(ps, "Length", "Float")), name + "_Length")
        require(
            not expressions[name] and not expressions[sk],
            "unsupported PartDesign expression target",
        )
        reverse = flag(ps, "Reversed")
        mid = side == 2 or flag(ps, "Midplane")
        z = xyz["z"]
        if mid:
            z = f"({z})-({length})/2"
        elif reverse != pocket:
            z = f"({z})-({length})"
        features.append(
            dict(
                name=name,
                op="pocket" if pocket else "pad",
                sketch=sk,
                length=length,
                reversed=reverse,
                midplane=mid,
            )
        )
        tool = None
        for shape in loops:
            key = f"n{len(nodes)}"
            for axis in "xy":
                shape[axis] = f"({xyz[axis]})+({shape[axis]})"
            nodes.append(dict(id=key, z=z, h=length, **shape))
            if tool is None:
                tool = key
            else:
                cut = f"n{len(nodes)}"
                nodes.append(dict(id=cut, op="cut", a=tool, b=key))
                tool = cut
        if final is None:
            final = tool
        else:
            combined = f"n{len(nodes)}"
            nodes.append(dict(id=combined, op="cut" if pocket else "union", a=final, b=tool))
            final = combined
        previous = name
    require(set(sketches) == {n for n, t in types.items() if t == SK}, "unused sketch")
    part = body_props["Shape"].find("Part")
    require(
        part is not None and part.get("file", "").lower().endswith((".brp", ".brep")),
        "missing stored Body shape",
    )
    doc = _indexed(root.findall("Properties/Property"))
    info = dict(
        program_version=root.get("ProgramVersion"),
        objects=metadata,
        declared_license=_value(doc, "License", "String", ""),
        declared_license_url=_value(doc, "LicenseURL", "String", ""),
        terminal_member=part.attrib["file"],
        source_recomputed=False,
        variable_map={k: v[0] for k, v in variables.items() if v[0] in params},
        guards=guards,
        partdesign=dict(
            body=body,
            tip=tip,
            features=features,
            sketches=sketches,
            scope="Affine XY constraints lowered to CSG. Free coordinates retain saved values. No general solver replay.",
        ),
    )
    return dict(parameters=params, nodes=nodes, final=final, metadata=info)
