"""Build a self-contained viewer from a synthetic Gen-25 benchmark."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq

from . import demo23, loft19_eval as scan, view24
from .organic16_mesh import check


def example(root, key):
    row = view24.result(root, key)
    folder = root / key
    current = json.loads((folder / "current/decision.json").read_text())
    selected = current.get("candidate")
    check(selected in (None, "polygon", "spline"), "unknown candidate")
    item = dict(
        name=demo23.NAMES[key][0],
        key=key,
        selected=selected,
        source=dict(
            label="Complete reference mesh",
            genus=row["genus"],
            **view24.packed(demo23.fixture(key)),
        ),
    )
    for method, label in [
        ("previous", "Earlier reconstruction"),
        ("polygon", "Polygon reconstruction"),
        ("spline", "Neural spline reconstruction"),
    ]:
        score = row["scores"].get(method)
        item[method] = None
        if score is None:
            continue
        directory = folder / "previous" if method == "previous" else folder / "current" / method
        decision = (
            json.loads((directory / "decision.json").read_text())
            if method == "previous"
            else current
        )
        shape = cq.importers.importStep(str(directory / "part.step")).val()
        item[method] = dict(
            label=label,
            genus=decision["genus"],
            iou=score["iou"],
            sections=score["sections"],
            **view24.packed(scan.triangles(shape)),
        )
    check(selected is None or item[selected] is not None, "missing selected shape")
    return item


def render(root, output):
    manifest = json.loads((root / "manifest.json").read_text())
    check("index" in manifest and manifest["index"] is None, "requires synthetic benchmark")
    rows = [example(root, key) for key in demo23.NAMES]
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    template = (
        (scripts / "view25.html")
        .read_text()
        .replace("/*CANVAS*/\n", (scripts / "view-canvas.js").read_text())
    )
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("/*DATA*/", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    os.umask(0o077)
    render(**vars(parser.parse_args()))
