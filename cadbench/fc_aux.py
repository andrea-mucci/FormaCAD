"""Select a unique design upstream of recognized CAM jobs or FEM analysis.

This static pass never deserializes proxies. The normal geometry translator and
stored-shape comparison still have to succeed. CAM clones are manufacturing
placements; the returned part stays in its original design frame.
"""

from .import_fc import _indexed, _position, _value

FEM = {
    "App::MaterialObjectPython",
    "Fem::ConstraintFixed",
    "Fem::ConstraintForce",
    "Fem::ConstraintPressure",
    "Fem::ConstraintContact",
    "Fem::FemAnalysisPython",
    "Fem::FemAnalysis",
    "Fem::FemMeshObject",
    "Fem::FemResultObject",
    "Fem::FemResultObjectPython",
    "Fem::FemSolverObjectPython",
}
CAM_PROXY = {
    ("App::FeaturePython", "Path.Base.SetupSheet", "SetupSheet"),
    ("Part::FeaturePython", "Path.Tool.Bit", "ToolBit"),
    ("Part::FeaturePython", "Path.Main.Stock", "StockFromBase"),
}
CLONE = ("Part::FeaturePython", "draftobjects.clone", "Clone")
JOB = ("Path::FeaturePython", "Path.Main.Job", "ObjectJob")
GROUP = "App::DocumentObjectGroup"


def _links(props, key):
    node = props[key].find("LinkList")
    if (
        node is None
        or len(node) != int(node.get("count", "-1"))
        or any(x.tag != "Link" for x in node)
    ):
        raise ValueError(f"invalid link list {key}")
    return [x.attrib["value"] for x in node]


def _cam(types, ps):
    proxies = {}
    for n, t in types.items():
        proxy = ps[n].get("Proxy")
        if proxy is not None and len(proxy) == 1 and proxy[0].tag == "Python":
            proxies[n] = (t, proxy[0].get("module", ""), proxy[0].get("class", ""))
    jobs = [n for n, v in proxies.items() if v == JOB]
    if not jobs:
        return {}, None
    ignored = {
        n: "CAM resource"
        for n, v in proxies.items()
        if v in CAM_PROXY or (v[0] == "Path::FeaturePython" and v[1].startswith("Path."))
    }
    targets = set()
    for job in jobs:
        group = _value(ps[job], "Model", "Link")
        if types.get(group) != GROUP:
            raise ValueError("unresolved CAM model group")
        links = _links(ps[group], "Group")
        if len(links) != 1:
            raise ValueError("ambiguous CAM model")
        clone = links[0]
        if proxies.get(clone) != CLONE or _value(ps[clone], "PathResource", "String") != "Model":
            raise ValueError("unsupported CAM model link")
        sources = _links(ps[clone], "Objects")
        if len(sources) != 1:
            raise ValueError("ambiguous CAM source")
        target = sources[0]
        targets.add(target)
        ignored[clone] = "CAM model placement"
        stock = _value(ps[job], "Stock", "Link")
        if proxies.get(stock) == CLONE:
            if _value(ps[stock], "PathResource", "String") != "Stock" or _links(
                ps[stock], "Objects"
            ) != [target]:
                raise ValueError("ambiguous CAM stock clone")
            ignored[stock] = "CAM stock placement"
        elif (
            stock not in ignored
            or proxies[stock][1] != "Path.Main.Stock"
            or _value(ps[stock], "Base", "Link") != group
        ):
            raise ValueError("unsupported CAM stock link")
    if len(targets) != 1:
        raise ValueError("multiple CAM design targets")
    target = targets.pop()
    if types.get(target) != "PartDesign::Body":
        # The selected object must also be the terminal design, not an
        # intermediate primitive used by a later Boolean.
        for n, t in types.items():
            if t in {"Part::Cut", "Part::Fuse"}:
                children = [_value(ps[n], k, "Link") for k in ("Base", "Tool")]
            elif t == "Part::MultiFuse":
                children = _links(ps[n], "Shapes")
            else:
                continue
            if target in children:
                raise ValueError("CAM model refers to an intermediate feature")
        if (
            types.get(target)
            not in {"Part::Box", "Part::Cylinder", "Part::Cut", "Part::Fuse", "Part::MultiFuse"}
            or "PartDesign::Body" in types.values()
        ):
            raise ValueError("unsupported CAM design target")
    return ignored, target


def _additive(types, ps, decl, ignored):
    boxes = [n for n, t in types.items() if t == "PartDesign::AdditiveBox"]
    bodies = [n for n, t in types.items() if t == "PartDesign::Body"]
    if not boxes:
        return None
    if len(boxes) != 1 or len(bodies) != 1:
        raise ValueError("expected one AdditiveBox and one Body")
    box, body = boxes[0], bodies[0]
    bp, xp = ps[body], ps[box]
    if _links(bp, "Group") != [box] or _value(bp, "Tip", "Link") != box:
        raise ValueError("AdditiveBox must be the sole Body feature and tip")
    if (
        any(_position(bp, body).values())
        or bp["ExpressionEngine"].find(".//Expression") is not None
    ):
        raise ValueError("unsupported placed or driven AdditiveBox Body")
    for props in (bp, xp):
        if (
            _value(props, "BaseFeature", "Link", "")
            or _value(props, "Suppressed", "Bool", "false") != "false"
        ):
            raise ValueError("unsupported base or suppressed AdditiveBox")
    origin = _value(bp, "Origin", "Link")
    if types.get(origin) != "App::Origin":
        raise ValueError("missing AdditiveBox Body origin")
    ignored[origin] = "Body origin"
    for item in _links(ps[origin], "OriginFeatures"):
        if types.get(item) not in {"App::Line", "App::Plane", "App::Point"}:
            raise ValueError("unsupported origin feature")
        ignored[item] = "Body origin geometry"
    for k, p in bp.items():
        if "Link" in p.get("type", "") and k not in {"Group", "Origin", "Tip", "BaseFeature"}:
            raise ValueError("unsupported AdditiveBox Body dependency")
    ignored[body] = "single AdditiveBox container"
    if any(n not in ignored and n != box and t != "App::VarSet" for n, t in types.items()):
        raise ValueError("additional design outside AdditiveBox Body")
    # The Body is the published output. Compare against its exact stored shape.
    tip_file = xp["Shape"].find("Part")
    body_file = bp["Shape"].find("Part")
    if tip_file is None or body_file is None:
        raise ValueError("missing AdditiveBox shape")
    info = dict(body=body, tip=box, type=types[box], tip_member=tip_file.attrib["file"])
    tip_file.set("file", body_file.attrib["file"])
    decl[box].set("type", "Part::Box")
    return info


def normalize(root):
    """Normalize in place on a disposable XML tree. Preserve exclusion reasons."""
    decl = _indexed(root.findall("Objects/Object"))
    data = _indexed(root.findall("ObjectData/Object"))
    if decl.keys() != data.keys() or not 1 <= len(data) <= 256:
        raise ValueError("inconsistent or oversized FreeCAD object graph")
    types = {n: o.attrib["type"] for n, o in decl.items()}
    if not (
        set(types.values()) & (FEM | {GROUP, "PartDesign::AdditiveBox", "Path::FeaturePython"})
    ):
        return root, {}
    ps = {n: _indexed(o.findall("Properties/Property")) for n, o in data.items()}
    ignored, target = _cam(types, ps)
    for n, t in types.items():
        if t in FEM:
            ignored[n] = "FEM analysis"
        elif t == GROUP:
            ignored[n] = "organizational group"
    body = _additive(types, ps, decl, ignored)
    if body:
        # Membership in this verified identity Body is structural, not
        # an external dependency. Drop its null BaseFeature link as well.
        tip = body["tip"]
        if "BaseFeature" in ps[tip]:
            data[tip].find("Properties").remove(ps[tip].pop("BaseFeature"))
    if not ignored:
        return root, {}
    objects = root.find("Objects")
    records = root.find("ObjectData")
    for dep in list(objects.findall("ObjectDeps")):
        if body and dep.get("Name") == body["tip"]:
            for child in list(dep):
                if child.get("Name") == body["body"]:
                    dep.remove(child)
            dep.set("Count", str(len(dep)))
        if dep.get("Name") in ignored:
            objects.remove(dep)
        elif any(child.get("Name") in ignored for child in dep):
            raise ValueError("design depends on excluded FreeCAD object")
    for n in data.keys() - ignored.keys():
        for prop in ps[n].values():
            if "Link" in prop.get("type", "") and any(
                item.get("value") in ignored for item in prop.iter()
            ):
                raise ValueError("design links to excluded FreeCAD object")
    exclusions = []
    for n, why in ignored.items():
        exclusions.append(dict(name=n, type=types[n], source_id=decl[n].get("id"), reason=why))
        objects.remove(decl[n])
        records.remove(data[n])
    for group in (objects, records):
        group.set("Count", str(len(data) - len(ignored)))
    return root, dict(excluded_objects=exclusions, cam_design_target=target, additive_box=body)
