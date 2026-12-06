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


def example(root, key, *, refined=False):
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
    labels = dict(LABELS)
    if refined:
        labels["curved"] = "Refined curved loft"
        item["protected"] = len(decision.get("protected_probes", []))
        item["parents"] = int(decision.get("child_parents", 0))
        item["overlap_only"] = decision.get("overlap_only")
        check(item["overlap_only"] in (*labels, None), "invalid overlap choice")
    for method, label in labels.items():
        score = row["scores"].get(method)
        item[method] = None
        if score is None:
            continue
        prior = folder / "base" if refined else folder
        base = prior / "base"
        if method == "curved":
            base = folder
        elif method == "fine":
            base = prior
        elif method in ("polygon", "spline"):
            base = base / "previous"
        shape = cq.importers.importStep(str(base / method / "part.step")).val()
        if method == "curved":
            recipe = json.loads((base / method / "recipe.json").read_text())
            mesh, mode = loft26.replay_mesh(shape, recipe)
            checks = json.loads((base / method / "checks.json").read_text())
            check(mode == checks.get("tessellation", "relative"), "changed loft tessellation")
            item["meshing"] = mode
        else:
            mesh = loft26.tessellate(shape) if method == "loft" else scan.triangles(shape)
        genus = decision["genus"][method]
        check((genus == row["genus"]) == score["same_genus"], "inconsistent tunnel score")
        evidence = decision.get("diagnostics", {}).get(method)
        metrics = (
            None
            if evidence is None
            else {k: float(evidence[k]) for k in ("section_support", "tunnel_support", "score")}
        )
        if refined and metrics is not None:
            retained = evidence["retained"]
            check(
                len(retained) == item["protected"] and all(type(x) is bool for x in retained),
                "invalid protected checks",
            )
            metrics.update(matched=sum(retained), eligible=bool(evidence["eligible"]))
        item[method] = dict(
            label=label, genus=genus, iou=score["iou"], metrics=metrics, **view24.packed(mesh)
        )
    for method in (item["selected"], item["previous"]):
        check(
            method is None or (method in labels and item[method] is not None),
            "missing chosen shape",
        )
    return item


def render(root, output):
    view26.export(
        root,
        output,
        example,
        "view27.html",
        substitutions={
            "{{CURRENT}}": "27",
            "{{PRIOR}}": "26",
            "{{OPTION}}": "",
            "{{PROTECTION}}": "",
            "{{RANK}}": "The score combines predicted material overlap, tunnel support and section agreement. Higher ranks first. Scores can exceed one.",
            "{{CHECKS}}": "Tunnel estimates disagree or are incomplete.",
            "/*PROTECTION*/": "",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    os.umask(0o077)
    render(**vars(parser.parse_args()))
