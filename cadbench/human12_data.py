"""Extract documented parameter choices, preserving historical train/test boundaries."""

import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

from . import human11_data as old
from .hybrid_native import require

PINS = Path(__file__).with_name("human12_sources.json")
SOURCES = old.SOURCES | {
    "trimesh": "mikedh/trimesh/c6e6200fcddb4f8f00b60b1167a31499c5ee5b18",
    "JSCAD": "jscad/OpenJSCAD.org/b4d808a34fccd3fc72a327921dfd9fa997de9d99",
}
TRAIN = (*old.TRAIN, "trimesh")
TEST = (*old.TEST, "JSCAD")


def fetch(path, pin, root=None):
    project, file = path.split("/", 1)
    if root is None:
        with urlopen(
            f"https://raw.githubusercontent.com/{SOURCES[project]}/{file}", timeout=45
        ) as stream:
            raw = stream.read()
    else:
        raw = (root / path).read_bytes()
    require(sha256(raw).hexdigest() == pin, "Changed historical input " + path)
    return raw.decode("utf-8-sig")


def read(root=None):
    pins = json.loads(old.PINS.read_text()) | json.loads(PINS.read_text())
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(pins, pool.map(lambda p: fetch(p, pins[p], root), pins), strict=True))


def trimesh(text):
    """Read only the first description line of a declared NumPy-style parameter."""
    for fn in ast.walk(ast.parse(text)):
        if not isinstance(fn, ast.FunctionDef) or not ast.get_docstring(fn):
            continue
        names = {a.arg for a in [*fn.args.args, *fn.args.kwonlyargs]}
        lines = text.splitlines()[fn.body[0].lineno - 1 : fn.body[0].end_lineno]
        active = False
        for i, line in enumerate(lines[:-1]):
            nxt = lines[i + 1]
            if re.fullmatch(r"-{3,}", nxt.strip()):
                active = line.strip() == "Parameters"
                continue
            match = re.fullmatch(r"(\s*)(\w+)\s*:\s*.+", line)
            if (
                active
                and match
                and match[2] in names
                and len(nxt) - len(nxt.lstrip()) > len(match[1])
            ):
                yield (fn.name, fn.lineno), fn.body[0].lineno + i + 1, match[2], nxt.strip()


def jscad(text):
    """JSDoc options with a corresponding property in the adjacent defaults object."""
    pattern = r"/\*\*((?:(?!\*/)[\s\S])*)\*/\s*const (\w+) = \(options[^)]*\) => \{\s*const defaults = \{([^{}]*)\}"
    for m in re.finditer(pattern, text):
        keys = set(re.findall(r"\b(\w+)\s*:", m[3]))
        for i, line in enumerate(m[1].splitlines(), text.count("\n", 0, m.start()) + 1):
            field = re.fullmatch(
                r"\s*\* @param \{[^}]+\} \[?options\.(\w+)(?:=.*?)?\]? - (.+)", line
            )
            if field and field[1] in keys:
                yield (m[2], m.start()), i, field[1], field[2]


def groups(path, text):
    project = path.split("/")[0]
    if project in old.EXTRACT:
        yield from old.groups(path, text)
        return
    extractor = {"trimesh": trimesh, "JSCAD": jscad}[project]
    blocks = defaultdict(list)
    for scope, line, key, description in extractor(text):
        if re.search("[a-zA-Z]", description):
            blocks[scope].append((line, key, description))
    for (scope, _), fields in blocks.items():
        keys = sorted({k for _, k, _ in fields})
        if len(keys) < 2 or len(keys) != len(fields):
            continue
        for line, key, description in fields:
            yield dict(
                project=project,
                path=path,
                scope=scope,
                line=line,
                key=key,
                choices=keys,
                text=description,
            )


def split(files):
    original = set(json.loads(old.PINS.read_text()))
    rows = [
        r for p in sorted(files, key=lambda p: (p not in original, p)) for r in groups(p, files[p])
    ]
    # The published Gen-11 baseline cannot unlearn matching JSCAD labels.
    # Exclude those new test rows before deduplication or any evaluation.
    prior = {
        old.normalized(r["text"])
        for r in old.split({p: files[p] for p in original if p in files})
        if r["project"] in old.TRAIN
    }
    rows = [r for r in rows if r["project"] != "JSCAD" or old.normalized(r["text"]) not in prior]
    seen = {old.normalized(r["text"]) for r in rows if r["project"] in TEST}
    for row in rows:
        key = old.normalized(row["text"])
        require(row["project"] in TRAIN + TEST, "Unknown source")
        if row["project"] in TRAIN:
            if key in seen:
                continue
            seen.add(key)
        yield row
