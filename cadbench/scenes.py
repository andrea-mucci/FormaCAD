"""Static multi-output CadQuery and rigid FreeCAD scene extraction."""

import argparse
import ast
import math
from pathlib import Path
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from .fixtures import write_json
from .import_fc import _read, _indexed, _value, MIB, IDENT
from .import_cq import require
from .phase1 import ROOT, fingerprint
from .split_sweeps import split
from .sweeps import extract

IDENTITY = [0, 0, 0, 1]
# Match every statement and keyword. Only numeric slots vary. Repeated slots must agree.
OFFSET = """import cadquery as cq
result=cq.Workplane('front').box(W,D,H)
result=result.faces('<X').workplane(offset=Gap)
result=result.circle(R).extrude(T)
show_object(result)"""
CASE = """import cadquery as cq
from cadquery.selectors import AreaNthSelector
case_bottom=cq.Workplane('XY').rect(W,D).extrude(H).edges('|Z or <Z').fillet(R).faces('>Z').shell(T).faces('>Z').wires(AreaNthSelector(-1)).toPending().workplane().offset2D(-Inset).extrude(Lip).faces('>Z[-2]').wires(AreaNthSelector(0)).toPending().workplane().cutBlind(Cut)
case_top=cq.Workplane('XY').move(Shift).rect(W,D).extrude(Lid).edges('|Z or >Z').fillet(R).faces('<Z').shell(T).faces('<Z').wires(AreaNthSelector(-1)).toPending().workplane().offset2D(-Inset).cutBlind(-Lip)
show_object(case_bottom)
show_object(case_top,options={'alpha':0.5})"""


def match(template, tree):
    values = {}

    def visit(a, b):
        if isinstance(a, ast.Name) and a.id[0].isupper() and a.id != "AreaNthSelector":
            require(
                isinstance(b, ast.Constant)
                and type(b.value) in (int, float)
                and 0 < b.value < 10000,
                "expected positive dimension",
            )
            require(values.setdefault(a.id, b.value) == b.value, "inconsistent dimensions")
        elif isinstance(a, ast.AST):
            require(type(a) is type(b), "unsupported scene syntax")
            for k, v in ast.iter_fields(a):
                visit(v, getattr(b, k))
        elif isinstance(a, list):
            require(isinstance(b, list) and len(a) == len(b), "unexpected statements or arguments")
            for x, y in zip(a, b):
                visit(x, y)
        else:
            require(type(a) is type(b) and a == b, "unexpected scene token")

    visit(ast.parse(template), tree)
    return values


def instance(name, kind, xyz=(0, 0, 0), rotation=IDENTITY, **data):
    return dict(name=name, kind=kind, xyz_mm=list(xyz), quaternion_xyzw=list(rotation), **data)


def cq_scene(raw):
    require(len(raw) <= 65536, "oversized scene")
    tree = ast.parse(raw)
    require(sum(1 for _ in ast.walk(tree)) <= 2500, "oversized syntax tree")
    if any(isinstance(n, ast.Attribute) and n.attr == "sweep" for n in ast.walk(tree)):
        parts = [
            instance(name, "sweep", shift, graph=extract(ast.parse(program)))
            for name, shift, program in split(raw)
        ]
        require(2 <= len(parts) <= 32, "expected 2–32 displayed parts")
        return dict(kind="sweeps", parts=parts)
    if any(isinstance(n, ast.ImportFrom) and n.module == "cadquery.selectors" for n in tree.body):
        p = match(CASE, tree)
        require(
            min(p["W"], p["D"]) > 2 * p["R"]
            and p["H"] > p["R"]
            and p["Lid"] > p["R"] + p["Lip"]
            and p["Inset"] < p["T"]
            and p["Cut"] > p["Lip"],
            "unsupported case dimensions",
        )
        return dict(
            kind="case",
            parameters=p,
            parts=[instance("Bottom", "bottom"), instance("Lid", "lid", [p["Shift"], 0, 0])],
        )
    if sum(isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) for s in tree.body) > 1:
        from .placed import extract as placed

        return placed(tree)
    p = match(OFFSET, tree)
    return dict(
        kind="offset", parameters=p, parts=[instance("Box", "box"), instance("Disc", "disc")]
    )


def pose(ps, key):
    p = ps[key].find("PropertyPlacement")
    xyz = [float(p.attrib["P" + a]) for a in "xyz"]
    q = [float(p.attrib["Q" + str(i)]) for i in range(4)]
    require(all(map(math.isfinite, xyz)) and abs(math.hypot(*q) - 1) < 1e-8, "invalid pose")
    return xyz, q


def rigid(source, out):
    with ZipFile(source) as z:
        require(len(z.namelist()) == len(set(z.namelist())), "duplicate archive members")
        doc = ET.fromstring(_read(z, "Document.xml", 8 * MIB))
        types = {n: o.attrib["type"] for n, o in _indexed(doc.findall("Objects/Object")).items()}
        props = {
            n: _indexed(o.findall("Properties/Property"))
            for n, o in _indexed(doc.findall("ObjectData/Object")).items()
        }
        require(types.keys() == props.keys() and len(types) <= 512, "invalid object table")
        roots = [n for n, t in types.items() if t in ("Assembly::AssemblyObject", "App::Part")]
        require(len(roots) == 1, "expected one flat assembly")
        root = props[roots[0]]
        group = [o.attrib["value"] for o in root["Group"].findall("LinkList/Link")]
        names = [n for n in group if types[n] == "App::Link"]
        require(
            2 <= len(names) <= 64
            and len(set(names)) == len(names)
            and set(names) == {n for n, t in types.items() if t == "App::Link"},
            "incomplete link list",
        )
        allowed = {
            "Assembly::AssemblyObject",
            "App::Part",
            "App::Link",
            "Part::Feature",
            "App::DocumentObjectGroup",
            "App::Origin",
            "App::Line",
            "App::Plane",
            "App::Point",
            "Assembly::JointGroup",
            "App::FeaturePython",
        }
        require(set(types.values()) <= allowed, "unsupported component type")
        require(
            all("Shape" not in props[n] for n, t in types.items() if t == "App::FeaturePython"),
            "unsupported extra shape",
        )
        parts = []
        total = 0
        for i, n in enumerate(names):
            ps = props[n]
            link = ps["LinkedObject"].find("XLink")
            require(
                link is not None and not link.get("file") and len(link) == 0,
                "expected a local whole-object link",
            )
            target = link.attrib["name"]
            require(IDENT.fullmatch(n) and types[target] == "Part::Feature", "unsupported target")
            require(
                _value(ps, "LinkTransform", "Bool", "false") == "false"
                and int(_value(ps, "ElementCount", "Integer", "0")) == 0,
                "nested transforms and arrays unsupported",
            )
            require(float(_value(ps, "Scale", "Float", "1")) == 1, "scaled link")
            if "ScaleVector" in ps:
                v = ps["ScaleVector"].find("PropertyVector")
                require(all(float(v.attrib["value" + a]) == 1 for a in "XYZ"), "scaled link")
            brep = props[target]["Shape"].find("Part").attrib["file"]
            total += z.getinfo(brep).file_size
            require(total <= 128 * MIB, "oversized assembly")
            path = out / f"local-{i}.brep"
            path.write_bytes(_read(z, brep, 32 * MIB))
            parts.append(
                instance(n, "rigid", *pose(ps, "LinkPlacement"), target=target, brep=path.name)
            )
        require(
            {p["target"] for p in parts} == {n for n, t in types.items() if t == "Part::Feature"},
            "unaccounted shapes",
        )
        root_xyz, root_q = pose(root, "Placement")
        return dict(kind="rigid", root_xyz=root_xyz, root_q=root_q, parts=parts)


def worker(out, *args):
    with (out / "native.log").open("ab") as log:
        subprocess.run(
            [ROOT / "scripts/freecad-python", ROOT / "cadbench/scene_fc.py", out.resolve(), *args],
            check=True,
            timeout=360,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def convert(source, out, probe=False):
    out.mkdir(parents=True, exist_ok=False)
    digest = fingerprint(source)
    scene = (
        rigid(source, out) if source.suffix.lower() == ".fcstd" else cq_scene(source.read_bytes())
    )
    scene.update(source=source.name, sha256=digest, training_approved=False, schema="scene/1")
    write_json(out / "scene.json", scene)
    worker(out, *(["probe"] if probe else []))
    return scene


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    print(convert(a.source, a.output)["kind"])


if __name__ == "__main__":
    main()
