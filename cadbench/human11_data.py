"""Pair historical parameter descriptions with fields declared in pinned CAD sources."""

import ast
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
from urllib.request import urlopen

from .hybrid_native import require

PINS = Path(__file__).with_name("human11_sources.json")
SOURCES = {
    "BOSL2": "BelfrySCAD/BOSL2/f174071dc2e2529591ab87417e87d8daead0b1bb",
    "build123d": "gumyr/build123d/c57a4a66ba59224a18af10d3af0eb71c3cb96851",
    "FreeCAD": "FreeCAD/FreeCAD/d29fd7d9cb9fb280a1eb47f55e3c73c46d637ba2",
    "cadquery": "CadQuery/cadquery/184a985066284c3895dc58499c0b6bcafaaaa15f",
}
TRAIN = ("BOSL2", "build123d")
TEST = ("FreeCAD", "cadquery")


def fetch(path, pin, root=None):
    project, file = path.split("/", 1)
    if root is None:
        with urlopen(
            f"https://raw.githubusercontent.com/{SOURCES[project]}/{file}", timeout=30
        ) as stream:
            raw = stream.read()
    else:
        raw = (root / path).read_bytes()
    require(sha256(raw).hexdigest() == pin, "Changed historical input " + path)
    return raw.decode("utf-8-sig")


def bosl(text):
    """Only adjacent documented module/function blocks with a matching declaration."""
    blocks = re.finditer(
        r"^// (?:Function|Module|Function&Module): (\w+)\(\)[^\n]*\n((?://[^\n]*\n)+)", text, re.M
    )
    for block in blocks:
        name, body = block.groups()
        decl = re.match(
            r"\s*(?:module|function)\s+" + re.escape(name) + r"\s*\(([^()]*)\)", text[block.end() :]
        )
        if not decl:
            continue
        keys = set(re.findall(r"(?:^|,)\s*(\w+)\s*(?==|,|$)", decl[1]))
        active = False
        for i, line in enumerate(body.splitlines(), text.count("\n", 0, block.start()) + 2):
            if line.startswith("// Arguments:"):
                active = True
            elif re.match(r"^// [^ ]", line):
                active = False
            elif active:
                match = re.fullmatch(r"//\s+(\w+)\s+=\s+(.+)", line)
                if match and match[1] in keys:
                    yield (name, block.start()), i, match[1], match[2]


def build123d(text):
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or not ast.get_docstring(node):
            continue
        fn = node
        if isinstance(node, ast.ClassDef):
            fn = next(
                (v for v in node.body if isinstance(v, ast.FunctionDef) and v.name == "__init__"),
                None,
            )
            if fn is None:
                continue
        keys = {a.arg for a in [*fn.args.args, *fn.args.kwonlyargs]}
        active = False
        for i, line in enumerate(
            ast.get_docstring(node, clean=False).splitlines(), node.body[0].lineno
        ):
            if line.strip() == "Args:":
                active = True
            elif re.fullmatch(r"\s*\w+:\s*", line):
                active = False
            elif active:
                m = re.fullmatch(r"\s*(\w+)\s*(?:\([^:]*\))?:\s+(.+)", line)
                if m and m[1] in keys:
                    yield (node.name, node.lineno), i, m[1], m[2]


def freecad(text):
    constructors = list(re.finditer(r"^(\w+)::\1\s*\(", text, re.M))
    for j, ctor in enumerate(constructors):
        end = constructors[j + 1].start() if j + 1 < len(constructors) else len(text)
        for match in re.finditer(
            r'ADD_PROPERTY_TYPE\(\s*(\w+)\s*,[^;]*?,\s*"([^"\n]+)"\s*\)\s*;',
            text[ctor.start() : end],
        ):
            yield (
                (ctor[1], ctor.start()),
                text.count("\n", 0, ctor.start() + match.start()) + 1,
                match[1],
                match[2],
            )


def cadquery(text):
    lines = text.splitlines()
    for node in ast.parse(text).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and type(node.value.value) in (float, int)
        ):
            comment = lines[node.lineno - 1].partition("#")[2].strip()
            if comment:
                yield ("example", 0), node.lineno, node.targets[0].id, comment


EXTRACT = {"BOSL2": bosl, "build123d": build123d, "FreeCAD": freecad, "cadquery": cadquery}


def groups(path, text):
    project = path.split("/")[0]
    blocks = defaultdict(list)
    for scope, line, key, words in EXTRACT[project](text):
        words = re.split(r"\s+Defaults?(?: to|:)", words)[0].strip()
        if re.search("[a-zA-Z]", words):
            blocks[scope].append((line, key, words))
    for (scope, _), fields in blocks.items():
        keys = sorted({k for _, k, _ in fields})
        if len(keys) < 2 or len(keys) != len(fields):
            continue
        for line, key, words in fields:
            yield dict(
                project=project,
                path=path,
                scope=scope,
                line=line,
                key=key,
                choices=keys,
                text=words,
            )


def normalized(text):
    return " ".join(re.findall("[a-z0-9]+", text.lower()))


def split(files):
    raw = [row for p, text in sorted(files.items()) for row in groups(p, text)]
    # Hold out whole projects. Remove any train description repeated in test,
    # even if paired with a different signature or field.
    held = {normalized(r["text"]) for r in raw if r["project"] in TEST}
    seen = set()
    rows = []
    for r in raw:
        t = normalized(r["text"])
        if r["project"] in TRAIN:
            if t in held or t in seen:
                continue
            seen.add(t)
        rows.append(r)
    return rows
