"""Read bounded FCStd XML and replay a small arithmetic dimension graph offline."""

import argparse
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

from . import inventory16 as inv, organic16 as org
from .inventory16 import check

NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
NAME = r"[A-Za-z_][A-Za-z_0-9]*"
REF = rf"{NAME}(?:\.{NAME}|\[\d+\])*"
TOKEN = re.compile(rf"\s*({NUMBER}|{REF}|[-+*/()])")
UNITS = {"mm": 1, "cm": 10, "m": 1000, "in": 25.4}


def unique(seq, key):
    rows = {}
    for item in seq:
        k = item.get(key)
        check(k and k not in rows, "missing or duplicate " + key)
        rows[k] = item
    return rows


def subtree(e):
    return dict(tag=e.tag, attributes=e.attrib, children=[subtree(c) for c in e])


def extract(path, *, include_types=False):
    path = Path(path)
    raw = org.blob(path.parent, path.name, inv.LIMIT)
    inv.archive(raw, [inv.TOTAL])
    with zipfile.ZipFile(BytesIO(raw)) as z:
        check("Document.xml" in z.namelist(), "missing Document.xml")
        root = inv.xml(z.read("Document.xml"))
    check(
        root.tag == "Document"
        and len(root.findall("Objects")) == len(root.findall("ObjectData")) == 1,
        "invalid document",
    )
    decl = unique(root.findall("./Objects/Object"), "name")
    data = unique(root.findall("./ObjectData/Object"), "name")
    check(0 < len(decl) <= 2048 and decl.keys() == data.keys(), "inconsistent object table")
    objects = {}
    edges = []
    formulas = {}
    aliases = {}
    cached = {}
    for name, d in decl.items():
        check(re.fullmatch(NAME, name), "unsupported object name")
        obj = objects[name] = dict(
            type=d.get("type"),
            properties={},
            geometry=[],
            external_geometry=[],
            constraints=[],
            cells=[],
            expressions={},
        )
        props = unique(data[name].findall("./Properties/Property"), "name")
        if include_types:
            obj["property_types"] = {key: p.get("type") for key, p in props.items()}
        for key, p in props.items():
            if "Link" in p.get("type", ""):
                for node in p.iter():
                    if node.tag in ("Link", "LinkSub", "XLink", "XLinkSub") and node.get("value"):
                        dest = node.get("value")
                        edges.append(
                            dict(
                                owner=name,
                                property=key,
                                target=dest,
                                resolved=dest in decl,
                                detail=subtree(node),
                            )
                        )
            if key in ("Geometry", "ExternalGeo", "ExternalGeometry"):
                target = "geometry" if key == "Geometry" else "external_geometry"
                obj[target].extend(subtree(g) for g in p.iter("Geometry"))
            elif key == "Constraints":
                obj["constraints"] = [
                    dict(c.attrib) for c in p.iter() if c.tag in ("Constrain", "Constraint")
                ]
            elif key.lower() == "cells":
                for address, c in unique(p.iter("Cell"), "address").items():
                    alias = c.get("alias")
                    content = c.get("content", "")
                    obj["cells"].append(dict(address=address, alias=alias, content=content))
                    full = name + "." + address
                    if alias:
                        alias = name + "." + alias
                        check(alias not in aliases, "duplicate cell alias")
                        aliases[alias] = full
                    if content.startswith("=") or re.fullmatch(
                        rf"[+-]?{NUMBER}\s*(?:mm|cm|m|in)?", content
                    ):
                        formulas[full] = content.removeprefix("=")
            elif key == "ExpressionEngine":
                for e in p.iter("Expression"):
                    target = e.get("path", "").lstrip(".")
                    check(target and target not in obj["expressions"], "invalid expression path")
                    obj["expressions"][target] = e.get("expression", "")
            elif len(p) == 1 and p[0].tag in (
                "Float",
                "Integer",
                "Bool",
                "String",
                "PropertyPlacement",
                "Placement",
                "Vector",
                "Enumeration",
            ):
                obj["properties"][key] = dict(p[0].attrib)
                if p[0].tag in ("Float", "Integer"):
                    cached[name + "." + key] = p[0].get("value")
        for n, c in enumerate(obj["constraints"]):
            key = f"{name}.Constraints[{n}]"
            cached[key] = c.get("Value")
            if c.get("Name"):
                alias = name + ".Constraints." + c["Name"]
                check(alias not in aliases, "duplicate constraint alias")
                aliases[alias] = key
    for name, obj in objects.items():
        for key, expr in obj["expressions"].items():
            target = name + "." + key
            target = aliases.get(target, target)
            check(target not in formulas, "duplicate expression target")
            formulas[target] = expr
    check(
        len(formulas) <= 8192 and not aliases.keys() & formulas.keys(),
        "ambiguous alias or excessive graph",
    )
    return dict(
        schema="formacad.native18.v1",
        source_sha256=org.digest(raw),
        objects=objects,
        links=edges,
        formulas=formulas,
        aliases=aliases,
        cached=cached,
        scope="Stored XML and restricted arithmetic only. No document execution, sketch solving or permission decision.",
    )


def bounded(value, dimension):
    check(
        math.isfinite(value) and abs(value) <= 1e9 and dimension in (0, 1, 2),
        "unsupported quantity",
    )
    return value, dimension


def arithmetic(expr, lookup):
    """Parse a small quantity language. Never evaluate host or native expressions."""
    tokens = []
    text = expr.strip()
    while text:
        m = TOKEN.match(text)
        check(m is not None and len(tokens) < 128, "unsupported expression syntax or length")
        tokens.append(m[1])
        text = text[m.end() :]
    tokens.reverse()

    def parse(priority=0, depth=0):
        check(tokens and depth < 24, "incomplete or deep expression")
        token = tokens.pop()
        if token in ("+", "-"):
            v, u = parse(3, depth + 1)
            if token == "-":
                v = -v
        elif token == "sqrt":
            check(tokens and tokens.pop() == "(", "expected square root argument")
            v, u = parse(0, depth + 1)
            check(tokens and tokens.pop() == ")" and v >= 0 and u in (0, 2), "invalid square root")
            v, u = math.sqrt(v), u // 2
        elif token == "(":
            v, u = parse(0, depth + 1)
            check(tokens and tokens.pop() == ")", "unbalanced expression")
        elif re.fullmatch(NUMBER, token):
            v, u = float(token), 0
            if tokens and tokens[-1] in UNITS:
                v, u = v * UNITS[tokens.pop()], 1
        else:
            check(re.fullmatch(REF, token), "unsupported reference")
            v, u = lookup(token)
        bounded(v, u)
        while tokens and tokens[-1] in ("+", "-", "*", "/"):
            level = 1 if tokens[-1] in ("+", "-") else 2
            if level <= priority:
                break
            op = tokens.pop()
            w, t = parse(level, depth + 1)
            if op in ("+", "-"):
                check(u == t, "incompatible dimensions")
                v += w if op == "+" else -w
            elif op == "*":
                v, u = v * w, u + t
            else:
                check(w != 0, "division by zero")
                v, u = v / w, u - t
            bounded(v, u)
        return v, u

    value = parse()
    check(not tokens, "unsupported trailing expression")
    return value


def literal(expr):
    check(
        re.fullmatch(rf"\s*[+-]?\s*{NUMBER}\s*(?:mm|cm|m|in)?\s*", expr),
        "expected literal dimension",
    )
    return arithmetic(expr, lambda _: None)


def solve(graph, edits=()):
    formulas = dict(graph["formulas"])
    aliases = graph["aliases"]
    changed = {}
    for command in edits:
        key, sep, value = command.partition("=")
        key = aliases.get(key, key)
        check(
            sep
            and key in formulas
            and key not in changed
            and graph["objects"][key.split(".")[0]]["type"] == "Spreadsheet::Sheet",
            "edit a unique literal cell",
        )
        check(literal(formulas[key])[1] == literal(value)[1], "keep the cell dimension")
        formulas[key] = changed[key] = value
    values = {}
    dependencies = {}
    errors = {}
    active = set()

    def resolve(key):
        if key in values:
            return values[key]
        check(
            key not in errors and key not in active and len(active) < 32 and key in formulas,
            "missing, cyclic, deep or unsupported dependency",
        )
        active.add(key)
        deps = dependencies[key] = []

        def lookup(ref):
            dest = ref if "." in ref else key.split(".")[0] + "." + ref
            dest = aliases.get(dest, dest)
            deps.append(dest)
            return resolve(dest)

        try:
            values[key] = arithmetic(formulas[key], lookup)
            return values[key]
        except ValueError as exc:
            errors[key] = str(exc)
            raise
        finally:
            active.remove(key)

    for key in formulas:
        try:
            resolve(key)
        except ValueError:
            pass
    out = {}
    for key, (value, unit) in values.items():
        result = out[key] = dict(value=value, unit=("scalar", "mm", "mm2")[unit])
        old = graph["cached"].get(key)
        if old is not None:
            result["matches_stored_number"] = math.isclose(
                value, float(old), rel_tol=1e-7, abs_tol=1e-6
            )
    return dict(edits=changed, values=out, dependencies=dependencies, unresolved=errors)


def inspect(path, edits=()):
    graph = extract(path)
    base = graph["baseline"] = solve(graph)
    if edits:
        result = graph["edited"] = solve(graph, edits)
        check(
            result["unresolved"].keys() <= base["unresolved"].keys(),
            "edit invalidates a supported formula",
        )
        result["changed"] = [k for k, v in result["values"].items() if v != base["values"].get(k)]
    objects = graph["objects"]
    graph["summary"] = dict(
        objects=len(objects),
        types=dict(Counter(o["type"] for o in objects.values())),
        links=len(graph["links"]),
        unresolved_links=sum(not e["resolved"] for e in graph["links"]),
        geometry=sum(len(o["geometry"]) for o in objects.values()),
        constraints=sum(len(o["constraints"]) for o in objects.values()),
        cells=sum(len(o["cells"]) for o in objects.values()),
        expressions=sum(len(o["expressions"]) for o in objects.values()),
        formulas=len(graph["formulas"]),
        evaluated=len(base["values"]),
        matching_cache=sum(v.get("matches_stored_number", False) for v in base["values"].values()),
        mismatched_cache=sum(
            v.get("matches_stored_number") is False for v in base["values"].values()
        ),
    )
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["inspect", "edit", "pad"]:
        p = sub.add_parser(name)
        p.add_argument("source", type=Path)
        p.add_argument("--output", type=Path, required=True)
        if name != "inspect":
            p.add_argument("--set", action="append", required=name == "edit", default=[])
        if name == "pad":
            p.add_argument("--feature", required=True)
    args = parser.parse_args()
    try:
        graph = inspect(args.source, getattr(args, "set", ()))
        if args.command == "pad":
            from .native18_pad import export

            result = export(graph, args.feature, args.output)
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as f:
                json.dump(graph, f, indent=2, allow_nan=False)
            result = graph["summary"]
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, ET.ParseError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
