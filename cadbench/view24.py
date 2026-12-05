"""Build a self-contained viewer for the four synthetic Gen-24 CAD comparisons."""

import argparse
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np

from . import demo23, loft19_eval as scan, sections20
from .organic16_mesh import check


def packed(tri):
    vertices, faces = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    return dict(vertices=vertices.round(6).tolist(), faces=faces.tolist())


def result(root, key):
    row = json.loads((root / key / "score.json").read_text())
    check(row["project"] == key, "unexpected example identity")
    return row


def candidate(folder, method, audit, genus):
    if method is None or method not in audit:
        return None
    labels = {
        "loft": "Contour loft",
        "layers": "Stacked sections",
        "smooth": "Smooth profiles",
        "guided": "Neural guidance",
    }
    check(method in labels, "unknown candidate")
    directory = folder / method
    tri = (
        sections20.world(directory)
        if method == "loft"
        else scan.triangles(cq.importers.importStep(str(directory / "part.step")).val())
    )
    return dict(
        **packed(tri),
        label=labels[method],
        genus=genus,
        **{k: audit[method][k] for k in ("iou", "missing_fraction", "extra_fraction")},
    )


def example(root, key, sparse):
    row = result(root, key)
    decision = row["decision"]
    source = dict(
        label="Complete mesh", genus=decision["source_genus"], **packed(demo23.fixture(key))
    )
    item = dict(name=demo23.NAMES[key][0], key=key, source=source)
    for name, field in [("previous", "previous"), ("combined", "candidate")]:
        method = decision[field]
        genus = decision["candidates"][method]["genus"] if method else None
        if name == "combined" and method == decision["previous"]:
            item[name] = item["previous"]
        else:
            item[name] = candidate(root / key, method, row["audit"], genus)
    if sparse is not None:
        other = result(sparse, key)
        item["guided"] = candidate(
            sparse / key, "guided", other["audit"], other["decision"]["guided"].get("genus")
        )
    return item


def render(root, output, sparse=None):
    rows = [example(root, key, sparse) for key in demo23.NAMES]
    template = (Path(__file__).resolve().parents[1] / "scripts/view24.html").read_text()
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(template.replace("/*DATA*/", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", required=True, type=Path, help="Synthetic full-mesh benchmark directory"
    )
    p.add_argument(
        "--sparse", type=Path, help="Optional synthetic registered-observation benchmark"
    )
    p.add_argument("--output", required=True, type=Path)
    os.umask(0o077)
    render(**vars(p.parse_args()))
