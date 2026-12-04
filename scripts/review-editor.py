"""Render a local correction editor or a separate human description form."""

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadbench.hybrid_geometry import _parse, compile_graph, ZONES  # noqa: E402

# Shared labels keep the drawing legend, editable fields and author specifications aligned.
FIELDS = {
    "plate": ["Rectangular plate", "Width", "Depth", "Thickness"],
    "disk": ["Circular disk", "Diameter", "Thickness"],
    "bore": ["Round through hole", "Diameter"],
    "square": ["Square through opening", "Side length"],
    "pocket": ["Blind circular pocket", "Diameter", "Cut depth"],
    "boss": ["Raised round boss", "Diameter", "Height"],
    "xholes": ["Two through holes along X", "Diameter"],
    "yholes": ["Two through holes along Y", "Diameter"],
    "xposts": ["Two raised posts along X", "Diameter", "Height"],
    "yposts": ["Two raised posts along Y", "Diameter", "Height"],
    "corners": ["Four through holes", "Diameter"],
    "studs": ["Four raised posts", "Diameter", "Height"],
}
REGIONS = ["Base", "Center", "Axis pair", "Four positions"]


def proposal(row):
    # Allow structurally correct proposals that fail clearance checks. The user can repair them.
    _parse(row["tokens"], row["values"])
    return {
        k: row[k]
        for k in (
            "tokens",
            "values",
            "prompt",
            "text",
            "issues",
            "question",
            "accept",
            "local",
            "previous",
            "agreement",
        )
        if k in row
    }


def card(row):
    """Only ship the requested drawing and its visible specification, never the target program."""
    key = row["id"]
    if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", key):
        raise ValueError("expected a short alphanumeric design ID")
    tokens, values = row["tokens"], row["values"]
    if len(set(values)) != len(values):
        raise ValueError("author studies require distinct independent values")
    compile_graph(tokens, values)
    steps = _parse(tokens, values)
    disk = steps[0][0] == "disk"
    base = [values[i] for i in steps[0][1]]
    w, d, h = base[0], base[0] if disk else base[1], base[-1]
    parts = []
    features = []
    for op, refs in steps:
        zone = next(i for i, ops in enumerate(ZONES) if op in ops)
        if zone == 0:
            placement = (
                "Centered on the origin. Width follows X and depth follows Y."
                if not disk
                else "Centered on the origin. The diameter gives both spans."
            )
            points = []
        elif zone == 1:
            placement = "At the center."
            points = [(0, 0)]
        elif zone == 2:
            axis = op[0].upper()
            placement = f"At positive and negative quarter spans on the {axis} axis. Keep this fraction when resizing."
            points = [(s * w / 4, 0) if axis == "X" else (0, s * d / 4) for s in (-1, 1)]
        else:
            placement = "At all combinations of positive and negative quarter spans in X and Y. Keep these fractions when resizing."
            points = [(x * w / 4, y * d / 4) for x in (-1, 1) for y in (-1, 1)]
        kind = (
            "raised"
            if op in ("boss", "xposts", "yposts", "studs")
            else "blind"
            if op == "pocket"
            else "through"
        )
        for x, y in points:
            features.append(
                dict(
                    x=x,
                    y=y,
                    size=values[refs[0]],
                    square=op == "square",
                    kind=kind,
                    z=values[refs[1]] if len(refs) == 2 else h,
                )
            )
        fields = [
            dict(label=label, group=chr(65 + idx), value=values[idx])
            for label, idx in zip(FIELDS[op][1:], refs, strict=True)
        ]
        parts.append(dict(name=FIELDS[op][0], placement=placement, fields=fields))
    return dict(id=key, shape=dict(w=w, d=d, h=h, disk=disk, features=features), parts=parts)


def render(source, output, study=False):
    if source.resolve() == output.resolve():
        raise ValueError("choose a separate HTML output")
    if study:
        data = [card(json.loads(line)) for line in source.read_text().splitlines() if line.strip()]
        if not data or len({r["id"] for r in data}) != len(data):
            raise ValueError("expected distinct study IDs")
        title = "Describe a part"
        script = "review-study.js"
    else:
        data = dict(
            initial=proposal(json.loads(source.read_text())),
            fields=FIELDS,
            zones=ZONES,
            regions=REGIONS,
        )
        title = "Review a CAD proposal"
        script = "review-editor.js"
    root = Path(__file__).parent
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (root / "review-shell.html").read_text().replace("<!--TITLE-->", title)
    html = html.replace("/*SHARED*/", (root / "review-shared.js").read_text()).replace(
        "/*APP*/", (root / script).read_text()
    )
    output.write_text(html.replace("/*DATA*/", payload))
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--study",
        action="store_true",
        help="read reference JSONL and build a voluntary human author form",
    )
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    try:
        render(a.source, a.output, a.study)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))
