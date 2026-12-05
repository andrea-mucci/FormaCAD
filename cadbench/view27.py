"""Compare synthetic Gen-26 and Gen-27 candidates with their topology evidence."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq

from . import demo23, loft19_eval as scan, loft26, view24, view26
from .organic16_mesh import check


LABELS = {
    "polygon": "Fixed polygon sections",
    "spline": "Neural spline sections",
    "adaptive": "Adaptive sections",
    "loft": "Continuous loft",
    "fine": "Fine sections",
}


def example(root, key):
    row = view24.result(root, key)
    folder = root / key
    decision = json.loads((folder / "decision.json").read_text())
    votes = decision.get("tunnel_votes", [None] * 5)
    check(
        len(votes) == 5 and all(v is None or type(v) is int and v >= 0 for v in votes),
        "invalid tunnel estimates",
    )
    item = dict(
        name=demo23.NAMES[key][0],
        key=key,
        selected=decision.get("candidate"),
        previous=decision.get("previous"),
        disagreement=bool(decision.get("topology_disagreement")),
        votes=votes,
        source=dict(
            label="Complete reference mesh",
            genus=row["genus"],
            **view24.packed(demo23.fixture(key)),
        ),
    )
    for method, label in LABELS.items():
        score = row["scores"].get(method)
        item[method] = None
        if score is None:
            continue
        base = folder / "base"
        if method == "fine":
            base = folder
        elif method in ("polygon", "spline"):
            base = base / "previous"
        shape = cq.importers.importStep(str(base / method / "part.step")).val()
        mesh = loft26.tessellate(shape) if method == "loft" else scan.triangles(shape)
        genus = decision["genus"][method]
        check((genus == row["genus"]) == score["same_genus"], "inconsistent tunnel score")
        evidence = decision.get("diagnostics", {}).get(method)
        metrics = (
            None
            if evidence is None
            else {k: float(evidence[k]) for k in ("section_support", "tunnel_support", "score")}
        )
        item[method] = dict(
            label=label, genus=genus, iou=score["iou"], metrics=metrics, **view24.packed(mesh)
        )
    for method in (item["selected"], item["previous"]):
        check(
            method is None or (method in LABELS and item[method] is not None),
            "missing chosen shape",
        )
    return item


def render(root, output):
    view26.export(root, output, example, "view27.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    os.umask(0o077)
    render(**vars(parser.parse_args()))
