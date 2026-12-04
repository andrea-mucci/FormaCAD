"""Recover the compiler's own advanced graphs. Require unchanged native dependencies.

This consistency digest detects stale metadata. It is not authentication. As for
other native inputs the caller must compare the stored final BREP to reconstruction.
"""

import ast
import hashlib
import json
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

SPATIAL = {"helix", "sections", "sweeps", "inclined", "fc_planes", "mixed"}
ADVANCED = {
    "frustum",
    "extrude",
    "revolve",
    "fillet",
    "chamfer",
    "shell_top",
    "inner_chamfer",
} | SPATIAL


def indexed(elements):
    result = {e.attrib["name"]: e for e in elements}
    if len(result) != len(elements):
        raise ValueError("duplicate native declaration")
    return result


def shape_of(obj):
    part = obj.find("Properties/Property[@name='Shape']/Part")
    if part is None or not part.get("file", "").lower().endswith((".brp", ".brep")):
        raise ValueError("missing terminal BREP")
    return part.attrib["file"]


def tree(e, live=False):
    skip = {"status", "shadow", "LabelPosition", "LabelDistance", "IsVisible"}
    if live and e.tag == "Circle":
        # Solved center and radius change when a linked sketch is edited.
        skip.update(("CenterX", "CenterY", "Radius"))
    if e.tag == "Constrain":
        skip.add("Value")
    if e.tag == "PropertyPlacement":
        skip.update(("Px", "Py", "Pz"))
    if e.tag in ("LineSegment", "ArcOfCircle", "GeomPoint"):
        return [e.tag]
    attrs = {k: v for k, v in e.attrib.items() if k not in skip}
    if e.tag == "PropertyPlacement":
        # Reopening a native file normalizes the orientation quaternion.
        attrs = {k: round(float(v), 12) for k, v in attrs.items()}
    return [e.tag, attrs, [tree(c, live) for c in e]]


def signature(root, recipe):
    types = {k: v.attrib["type"] for k, v in indexed(root.findall("Objects/Object")).items()}
    data = indexed(root.findall("ObjectData/Object"))
    if types.keys() != data.keys() or len(types) > 2048:
        raise ValueError("inconsistent native feature list")
    spatial = any(n["op"] in SPATIAL for n in recipe["nodes"])
    live = any(n.get("live") and n["op"] == "fc_planes" for n in recipe["nodes"])
    shell = any(n["op"] == "shell_top" for n in recipe["nodes"])
    mixed = any(n["op"] == "mixed" for n in recipe["nodes"])
    tilted = {recipe["names"][n["id"]] for n in recipe["nodes"] if n["op"] == "tilted_cylinder"}
    deps = {}
    for name, obj in data.items():
        props = indexed(obj.findall("Properties/Property"))
        # Compare expressions rather than their last evaluated numeric cache.
        driven = (
            {
                e.get("path", "").lstrip(".")
                for e in obj.findall("Properties/Property/ExpressionEngine/Expression")
            }
            if mixed or name in tilted
            else set()
        )
        deps[name] = {
            k: tree(p, live)
            for k, p in props.items()
            if "Link" in p.get("type", "")
            or (
                mixed
                and k not in driven
                and k
                in {
                    "Normal",
                    "MirrorPlane",
                    "Base",
                    "Angle",
                    "Radius",
                    "Length",
                    "Width",
                    "Height",
                    "DirMode",
                    "LengthFwd",
                    "LengthRev",
                }
            )
            or (live and k in {"MapMode", "AttachmentOffset", "MapReversed", "Type", "SideType"})
            or (
                spatial
                and k
                in {
                    "Edges",
                    "Frenet",
                    "Transition",
                    "Linearize",
                    "Ruled",
                    "Parameterization",
                    "Close",
                    "Closed",
                    "MakeFace",
                    "Fuse",
                    "Refine",
                }
            )
            or (shell and k in {"Intersection", "SelfIntersection", "Join", "Mode"})
            or k
            in {
                "ExpressionEngine",
                "Geometry",
                "Constraints",
                "Placement",
                "Axis",
                "Dir",
                "Solid",
                "Reversed",
                "UseAllEdges",
                "ChamferType",
                "Suppressed",
            }
        }
        if name in tilted and "Placement" in driven:
            # The entire placement is expression-driven. Its cached quaternion
            # changes on an angle edit. Keep hashing the driving expression.
            deps[name].pop("Placement", None)
    raw = json.dumps([types, deps, recipe], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def attach(doc, job, names, path):
    # Capture FreeCAD's canonical expression spelling after serialization.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        probe = Path(tmp) / "probe.FCStd"
        doc.saveCopy(str(probe))
        with ZipFile(probe) as z:
            root = ET.fromstring(z.read("Document.xml"))
    recipe = dict(
        nodes=job["nodes"], final=job["final"], names=names, parameters=sorted(job["parameters"])
    )
    if "frame_features" in job.get("metadata", {}):
        recipe["frame_features"] = job["metadata"]["frame_features"]
        if "plate_finish" in job["metadata"]:
            recipe["plate_finish"] = job["metadata"]["plate_finish"]
        if "relations" in job["metadata"]:
            recipe["relations"] = job["metadata"]["relations"]
    if job.get("history_scope") == "profile_snapshot":
        recipe["history_scope"] = "profile_snapshot"
    doc.Dimensions.addProperty("App::PropertyString", "CadbenchGraph", "Provenance")
    doc.Dimensions.CadbenchGraph = json.dumps(
        dict(recipe=recipe, signature=signature(root, recipe)), separators=(",", ":")
    )
    doc.recompute()


def translate(root):
    try:
        return recover(root)
    except (AttributeError, IndexError, KeyError, RecursionError, TypeError) as exc:
        raise ValueError("malformed native reconstruction metadata") from exc


def recover(root):
    from .design import resolve

    data = indexed(root.findall("ObjectData/Object"))
    props = indexed(data["Dimensions"].findall("Properties/Property"))
    payload = json.loads(props["CadbenchGraph"].find("String").attrib["value"])
    recipe = payload["recipe"]
    if signature(root, recipe) != payload["signature"]:
        raise ValueError("native feature dependencies or embedded graph changed")
    if any(n["op"] == "helix" for n in recipe["nodes"]):
        proxy = data["HelicalSpine"].find("Properties/Property[@name='Proxy']/Python")
        if proxy is None or (proxy.get("module"), proxy.get("class")) != (
            "cadbench.helix_fc",
            "Spine",
        ):
            raise ValueError("missing native helical spine provider")
    params = {}
    for key in recipe["parameters"]:
        name = "Param_" + key
        if (
            not re.fullmatch("[A-Za-z_][A-Za-z_0-9]*", key)
            or props[name].get("type") != "App::PropertyFloat"
        ):
            raise ValueError("invalid embedded parameter")
        params[name] = float(props[name].find("Float").attrib["value"])

    def rename(x):
        if isinstance(x, list):
            return [rename(v) for v in x]
        if not isinstance(x, str):
            return x
        expr = ast.parse(x.strip(), mode="eval")
        for n in ast.walk(expr):
            if isinstance(n, ast.Name):
                n.id = "Param_" + n.id
        return ast.unparse(expr.body)

    solved = any("solver" in n for n in recipe["nodes"])
    if "frame_features" in recipe or solved or any(n["op"] in SPATIAL for n in recipe["nodes"]):
        # Solver bindings already target Param_* properties. Keep the original driver keys.
        params = {k: params["Param_" + k] for k in recipe["parameters"]}
        nodes = recipe["nodes"]
    else:
        nodes = [
            {
                k: v if k in ("id", "op", "a", "b", "plane", "selector", "axis") else rename(v)
                for k, v in n.items()
            }
            for n in recipe["nodes"]
        ]
    final = recipe["final"]
    terminal = shape_of(data[recipe["names"][final]])
    graph = dict(
        parameters=params,
        nodes=nodes,
        final=final,
        metadata=dict(
            terminal_member=terminal,
            source_recomputed=False,
            recovery="embedded graph with checked native dependency signature",
        ),
    )
    if "frame_features" in recipe:
        from .unified_geometry import restore_frames

        restore_frames(
            graph, recipe["frame_features"], recipe.get("relations"), recipe.get("plate_finish")
        )
        graph["metadata"]["original_parameter_keys"] = True
    if any(n["op"] in SPATIAL for n in nodes):
        graph["metadata"]["original_parameter_keys"] = True
    if solved or any(n["op"] == "fc_planes" and n.get("live") for n in nodes):
        graph["metadata"]["history_scope"] = "original_constraints"
    if recipe.get("history_scope") == "profile_snapshot":
        graph["metadata"]["history_scope"] = "profile_snapshot"
    resolve(graph)
    return graph
