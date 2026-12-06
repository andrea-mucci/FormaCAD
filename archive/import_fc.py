"""Static, single-body FreeCAD Part and PartDesign importer.

Read saved XML, selected geometry and feature records as data. No source document
is loaded by FreeCAD. Validate the stored terminal BREP against a rebuild.
"""

import ast
import hashlib
import keyword
import math
from pathlib import Path
import re
from xml.etree import ElementTree as ET
import zipfile

MIB = 1024**2
TYPES = {"App::VarSet", "Part::Box", "Part::Cylinder", "Part::Cut", "Part::Fuse", "Part::MultiFuse"}
DIMS = {
    "Part::Box": {"Length": "w", "Width": "d", "Height": "h"},
    "Part::Cylinder": {"Radius": "r", "Height": "h"},
}
IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,95}")
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"


def _indexed(items, key="name"):
    out = {}
    for item in items:
        name = item.get(key, "")
        if not name or name in out:
            raise ValueError(f"missing or duplicate FreeCAD {key}: {name!r}")
        out[name] = item
    return out


def _number(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("nonfinite FreeCAD number")
    return value


def _value(props, name, tag, default=None):
    if name not in props and default is not None:
        return default
    child = props[name].find(tag)
    if child is None:
        raise ValueError(f"missing {tag} for {name}")
    return child.attrib["value"]


def _read(archive, name, limit):
    if archive.getinfo(name).file_size > limit:
        raise ValueError(f"oversized archive member {name}")
    with archive.open(name) as stream:
        data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise ValueError(f"empty or oversized archive member {name}")
    return data


def _expression(raw, variables, parameters):
    # FreeCAD stores internal lengths in mm. Only explicit mm literals are
    # stripped. Reject other units, dynamic references, functions and indexing.
    if len(raw) > 1024:
        raise ValueError("FreeCAD expression too long")
    text = re.sub(rf"(?<![\w.])({NUMBER})\s*mm\b", r"\1", raw.strip())
    if not re.fullmatch(r"[A-Za-z0-9_.+*/() \t-]+", text):
        raise ValueError(f"unsupported FreeCAD expression {raw!r}")
    tree = ast.parse(text, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("FreeCAD expression too complex")

    def convert(node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            key = node.value.id + "." + node.attr
            if key not in variables:
                raise ValueError(f"unresolved FreeCAD variable {key}")
            name, value = variables[key]
            parameters[name] = value
            return ast.Name(id=name, ctx=ast.Load())
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            _number(node.value)
            return node
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            node.operand = convert(node.operand)
            return node
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            node.left, node.right = convert(node.left), convert(node.right)
            return node
        raise ValueError(f"unsupported FreeCAD expression {raw!r}")

    return ast.unparse(convert(tree.body))


def _position(props, name):
    placement = props["Placement"].find("PropertyPlacement")
    if placement is None:
        raise ValueError(f"missing placement on {name}")
    q = [_number(placement.attrib[f"Q{i}"]) for i in range(4)]
    if any(abs(v) > 1e-12 for v in q[:3]) or abs(abs(q[3]) - 1) > 1e-12:
        raise ValueError(f"unsupported rotation on {name}")
    if int(_value(props, "MapMode", "Integer", "0")):
        raise ValueError(f"unsupported attachment on {name}")
    return {axis: _number(placement.attrib["P" + axis]) for axis in "xyz"}


def _graph(root):
    declarations = _indexed(root.findall("Objects/Object"))
    data = _indexed(root.findall("ObjectData/Object"))
    if declarations.keys() != data.keys() or not 1 <= len(data) <= 256:
        raise ValueError("inconsistent or oversized FreeCAD object graph")
    types = {n: obj.attrib["type"] for n, obj in declarations.items()}
    unknown = set(types.values()) - TYPES
    if unknown:
        raise ValueError(f"unsupported FreeCAD object types: {sorted(unknown)}")
    props, expressions, variables, reserved, metadata = {}, {}, {}, set(), {}
    for name, obj in data.items():
        if not IDENT.fullmatch(name) or keyword.iskeyword(name):
            raise ValueError(f"unsupported FreeCAD object identifier {name!r}")
        ps = props[name] = _indexed(obj.findall("Properties/Property"))
        for key, prop in ps.items():
            typ = prop.get("type", "")
            if "PropertyPythonObject" in typ or "PropertyXLink" in typ:
                raise ValueError(f"unsupported FreeCAD property {name}.{key}: {typ}")
            known_link = (
                types[name] in {"Part::Cut", "Part::Fuse"} and key in {"Base", "Tool"}
            ) or (types[name] == "Part::MultiFuse" and key == "Shapes")
            if "PropertyLink" in typ and not known_link:
                if (
                    prop.findall(".//Link")
                    or prop.findall(".//LinkSub")
                    or any(c.get("count") != "0" for c in prop)
                ):
                    raise ValueError(f"unsupported FreeCAD link {name}.{key}")
        expr = expressions[name] = {}
        for e in obj.findall("Properties/Property/ExpressionEngine/Expression"):
            path = e.attrib["path"].removeprefix(".")
            if path in expr:
                raise ValueError(f"duplicate expression on {name}.{path}")
            expr[path] = e.attrib["expression"]
        metadata[name] = dict(
            type=types[name],
            source_id=declarations[name].get("id"),
            label=_value(ps, "Label", "String", name),
            expressions=expr,
        )
        if types[name] != "App::VarSet":
            continue
        if expr:
            raise ValueError("derived VarSet properties are unsupported")
        for key, prop in ps.items():
            if prop.get("type") not in {
                "App::PropertyLength",
                "App::PropertyDistance",
                "App::PropertyFloat",
                "App::PropertyFloatConstraint",
                "App::PropertyInteger",
            }:
                continue
            if not IDENT.fullmatch(key) or keyword.iskeyword(key) or key in reserved:
                raise ValueError(f"ambiguous or unsupported variable {key}")
            reserved.add(key)
            tag = "Integer" if prop.get("type") == "App::PropertyInteger" else "Float"
            variables[name + "." + key] = (key, _number(_value(ps, key, tag)))
    nodes, parameters, links = {}, {}, {}
    for name, typ in types.items():
        if typ == "App::VarSet":
            continue
        ps, expr = props[name], expressions[name]
        pos = _position(ps, name)
        metadata[name]["translation_mm"] = pos
        if typ in DIMS:
            if typ == "Part::Cylinder":
                if any(
                    _number(_value(ps, k, "Float", str(v))) != v
                    for k, v in (("Angle", 360), ("FirstAngle", 0), ("SecondAngle", 0))
                ):
                    raise ValueError("partial or tapered cylinder is unsupported")
            allowed = set(DIMS[typ]) | {"Placement.Base." + axis for axis in pos}
            if expr.keys() - allowed:
                raise ValueError(f"unsupported expression targets on {name}")
            node = dict(id=name, op=typ.split("::")[1].lower())
            for key, field in DIMS[typ].items():
                if key in expr:
                    node[field] = _expression(expr[key], variables, parameters)
                else:
                    param = name + "_" + key
                    if param in reserved:
                        raise ValueError(f"duplicate parameter {param}")
                    reserved.add(param)
                    parameters[param] = _number(_value(ps, key, "Float"))
                    node[field] = param
            for axis, value in pos.items():
                key = "Placement.Base." + axis
                node[axis] = _expression(expr[key], variables, parameters) if key in expr else value
            links[name] = ()
        else:
            if expr or any(pos.values()):
                raise ValueError(f"unsupported transformed or driven Boolean {name}")
            if typ == "Part::MultiFuse":
                prop = ps["Shapes"]
                if (
                    prop.get("type") != "App::PropertyLinkList"
                    or len(prop) != 1
                    or prop[0].tag != "LinkList"
                ):
                    raise ValueError(f"unsupported MultiFuse link list on {name}")
                group = prop[0]
                if any(link.tag != "Link" for link in group):
                    raise ValueError(f"unsupported MultiFuse link on {name}")
                operands = tuple(link.attrib["value"] for link in group)
                if (
                    not 2 <= len(operands) <= 256
                    or int(group.attrib["count"]) != len(operands)
                    or len(set(operands)) != len(operands)
                ):
                    raise ValueError(f"invalid MultiFuse operands on {name}")
                links[name] = operands
                metadata[name]["operands"] = list(operands)
                # Preserve source order. Intermediate IDs contain a colon, which
                # cannot collide with any permitted source object identifier.
                chain = []
                a = operands[0]
                for i, b in enumerate(operands[1:], 1):
                    key = name if i == len(operands) - 1 else f"{name}:union:{i}"
                    chain.append(dict(id=key, op="union", a=a, b=b))
                    a = key
                nodes[name] = chain
                continue
            a, b = links[name] = tuple(_value(ps, key, "Link") for key in ("Base", "Tool"))
            node = dict(id=name, op="cut" if typ == "Part::Cut" else "union", a=a, b=b)
        nodes[name] = [node]
    children = {child for pair in links.values() for child in pair}
    if children - nodes.keys():
        raise ValueError("unresolved FreeCAD Boolean link")
    roots = nodes.keys() - children
    if len(roots) != 1:
        raise ValueError("expected exactly one terminal FreeCAD feature")
    final = roots.pop()
    ordered, seen, visiting = [], set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError("cyclic FreeCAD feature graph")
        if name in seen:
            return
        visiting.add(name)
        for child in links[name]:
            visit(child)
        visiting.remove(name)
        seen.add(name)
        ordered.extend(nodes[name])
        if len(ordered) > 512:
            raise ValueError("expanded FreeCAD graph exceeds 512 features")

    visit(final)
    if len(seen) != len(nodes):
        raise ValueError("disconnected FreeCAD feature graph")
    part = props[final]["Shape"].find("Part")
    if part is None or not part.get("file", "").lower().endswith((".brp", ".brep")):
        raise ValueError("missing terminal stored BREP")
    doc_props = _indexed(root.findall("Properties/Property"))
    info = dict(
        program_version=root.get("ProgramVersion"),
        objects=metadata,
        declared_license=_value(doc_props, "License", "String", ""),
        declared_license_url=_value(doc_props, "LicenseURL", "String", ""),
        terminal_member=part.attrib["file"],
        source_recomputed=False,
        variable_map={key: value[0] for key, value in variables.items() if value[0] in parameters},
    )
    return dict(parameters=parameters, nodes=ordered, final=final, metadata=info)


def extract(path: Path, reference: Path, *, snapshot=False) -> dict:
    """Translate supported native Part histories and copy their exact saved reference."""
    if Path(path).stat().st_size > 128 * MIB:
        raise ValueError("oversized FCStd input")
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) > 4096 or len(set(names)) != len(names):
                raise ValueError("duplicate or excessive FCStd members")
            if sum(i.file_size for i in archive.infolist()) > 256 * MIB:
                raise ValueError("oversized FCStd contents")
            # Reject DTDs before XML parsing, including alternate encodings.
            xml = _read(archive, "Document.xml", 8 * MIB).decode("utf-8-sig")
            if "\x00" in xml or "<!DOCTYPE" in xml.upper() or "<!ENTITY" in xml.upper():
                raise ValueError("unsupported XML declaration")
            root = ET.fromstring(xml)
            if root.tag != "Document":
                raise ValueError("expected FreeCAD Document.xml")
            from .fc_aux import normalize

            if (
                root.find(
                    "ObjectData/Object[@name='Dimensions']/Properties/Property[@name='CadbenchGraph']"
                )
                is not None
            ):
                from .native_graph import translate

                graph = translate(root)
                extra = {}
            else:
                root, extra = normalize(root)
                types = {obj.get("type") for obj in root.findall("Objects/Object")}
                from .fc_planes import needs_frames

                from .legacy import candidate, FINISH, translate as classic

                from . import classic_part, mixed

                if mixed.candidate(types):
                    graph = mixed.translate(root, archive)
                elif types in classic_part.TYPES:
                    graph = classic_part.translate(root)
                elif candidate(types) and "PartDesign::Body" not in types:
                    graph = classic(root, archive)
                elif candidate(types) and types.intersection(FINISH):
                    # Prefer live planar constraints and original finish controls.
                    from .partdesign import translate

                    try:
                        graph = translate(root)
                    except ValueError:
                        graph = classic(root, archive)
                elif "PartDesign::Pad" in types and needs_frames(root, types):
                    from .fc_planes import translate

                    try:
                        graph = translate(root, snapshot=snapshot)
                    except ValueError:
                        if not candidate(types):
                            raise
                        graph = classic(root, archive)
                elif "PartDesign::Revolution" in types or (
                    "PartDesign::Pad" in types and root.find(".//Geometry/ArcOfCircle") is not None
                ):
                    from .turning import translate

                    try:
                        graph = translate(root)
                    except ValueError:
                        if not candidate(types):
                            raise
                        graph = classic(root, archive)
                    if not snapshot and graph["nodes"][0]["op"] != "fc_planes":
                        from .solver_schema import recover

                        try:
                            graph = recover(graph, root)
                        except ValueError as exc:
                            graph["metadata"]["solver_fallback"] = str(exc)
                elif "PartDesign::Pad" in types:
                    from .partdesign import translate

                    graph = translate(root)
                else:
                    graph = _graph(root)
            graph["metadata"].update(extra)
            brep = _read(archive, graph["metadata"]["terminal_member"], 32 * MIB)
    except (
        KeyError,
        AttributeError,
        IndexError,
        ET.ParseError,
        zipfile.BadZipFile,
        SyntaxError,
        OverflowError,
        TypeError,
    ) as exc:
        raise ValueError(f"malformed or incomplete FCStd: {exc}") from exc
    graph["metadata"]["reference_sha256"] = hashlib.sha256(brep).hexdigest()
    with Path(reference).open("xb") as out:
        out.write(brep)
    return graph
