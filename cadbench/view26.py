"""Build a self-contained viewer from a synthetic Gen-26 benchmark."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq

from . import demo23, loft19_eval as scan, view24, loft26
from .organic16_mesh import check


def example(root, key):
    row = view24.result(root, key)
    folder = root / key
    decision = json.loads((folder / "decision.json").read_text())
    selected = decision.get("candidate")
    previous = decision.get("previous")
    labels = {
        "polygon": "Fixed polygon sections",
        "spline": "Neural spline sections",
        "adaptive": "Adaptive sections",
        "loft": "Continuous loft",
    }
    check(previous in (None, "polygon", "spline"), "unknown previous candidate")
    check(selected is None or selected in labels, "unknown selected candidate")
    item = dict(
        name=demo23.NAMES[key][0],
        key=key,
        selected=selected,
        disagreement=bool(decision.get("topology_disagreement")),
        source=dict(
            label="Complete reference mesh",
            genus=row["genus"],
            **view24.packed(demo23.fixture(key)),
        ),
    )
    # Store each mesh once even if both generations choose the same solid.
    item["previous"] = previous
    for method in labels:
        score = row["scores"].get(method)
        item[method] = None
        if score is None:
            continue
        directory = (
            folder / method if method in ("adaptive", "loft") else folder / "previous" / method
        )
        shape = cq.importers.importStep(str(directory / "part.step")).val()
        mesh = loft26.tessellate(shape) if method == "loft" else scan.triangles(shape)
        genus = decision["genus"][method]
        check((genus == row["genus"]) == score["same_genus"], "inconsistent tunnel score")
        item[method] = dict(
            label=labels[method],
            genus=genus,
            iou=score["iou"],
            agreement=decision.get("agreement", {}).get(method),
            **view24.packed(mesh),
        )
    for key in (selected, previous):
        check(key is None or item[key] is not None, "missing chosen shape")
    return item


def render(root, output):
    export(root, output, example, "view26.html")


def export(root, output, build, page, *, substitutions=None):
    manifest = json.loads((root / "manifest.json").read_text())
    check("index" in manifest and manifest["index"] is None, "requires synthetic benchmark")
    rows = [build(root, key) for key in demo23.NAMES]
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    template = (
        (scripts / page)
        .read_text()
        .replace("/*CONTROLS*/\n", (scripts / "view-controls.js").read_text())
        .replace("/*CANVAS*/\n", (scripts / "view-canvas.js").read_text())
    )
    for token, replacement in (substitutions or {}).items():
        check(token in template, "missing viewer placeholder")
        template = template.replace(token, replacement)
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("/*DATA*/", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    os.umask(0o077)
    render(**vars(parser.parse_args()))
