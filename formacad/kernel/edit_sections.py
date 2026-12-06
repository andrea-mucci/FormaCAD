"""Compile an offline material comparison from aligned source meshes and reopened CAD."""

import argparse
import base64
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np

import formacad.cli.gallery as gallery_module
import formacad.kernel.loft as loft_module
import formacad.eval.loft_scores as loft_scores_module
from formacad.data.mesh_io import check

SIDE = 640


def world(directory):
    recipe = json.loads((directory / "recipe.json").read_text())
    loft_module.validate(recipe)
    frame = recipe["source"]
    order = frame["local_order"]
    check(sorted(order) == [0, 1, 2], "invalid source axes")
    shape = cq.importers.importStep(str(directory / "part.step")).val()
    t = loft_scores_module.triangles(shape) + np.asarray(frame["origin_in_permuted_mm"])
    return t[:, :, np.argsort(order)]


def spans(t, z, x0, ys, pitch):
    y, x = loft_scores_module.intercepts(t, z, ys)
    order = np.lexsort((x, y))
    y = y[order].reshape(-1, 2)
    check(np.array_equal(y[:, 0], y[:, 1]), "unpaired row")
    edges = np.ceil((x[order] - x0) / pitch - 0.5).clip(0, len(ys)).astype(int).reshape(-1, 2)
    runs = np.column_stack((len(ys) - 1 - y[:, 0], edges))
    return base64.b64encode(runs.astype("<u2").tobytes()).decode()


def case(name, credit, source, candidates):
    check(candidates and "Source" not in candidates, "supply named CAD candidates")
    meshes = {"Source": loft_module.read(source), **{k: world(d) for k, d in candidates.items()}}
    lo = np.min([t.min((0, 1)) for t in meshes.values()], 0)
    hi = np.max([t.max((0, 1)) for t in meshes.values()], 0)
    width = float(max((hi - lo)[:2]) * 1.05)
    pitch = width / SIDE
    x0, y0 = ((lo + hi)[:2] - width) / 2
    ys = y0 + pitch * (np.arange(SIDE) + 0.471397)
    base = meshes["Source"][:, :, 2].min()
    height = meshes["Source"][:, :, 2].max() - base
    zs = base + height * (np.arange(61) + 0.537291) / 61
    layers = {}
    for key, t in meshes.items():
        a, b = t[:, :, 2].min(1), t[:, :, 2].max(1)
        layers[key] = [spans(t[(a < z) & (z < b)], z, x0, ys, pitch) for z in zs]
    return dict(name=name, credit=credit, width=width, z=(zs - base).tolist(), layers=layers)


def render(cases, output):
    page = (Path(__file__).resolve().parents[2] / "scripts/sections20.html").read_text()
    with output.open("x", encoding="utf-8") as f:
        f.write(page.replace("/*DATA*/", gallery_module.inline(dict(side=SIDE, cases=cases))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cad", nargs="+", type=Path, required=True)
    parser.add_argument("--credit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    os.umask(0o077)
    paths = {p.name: p for p in a.cad}
    check(len(paths) == len(a.cad), "use distinct directory names")
    render([case(a.source.stem, a.credit, a.source, paths)], a.output)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"gallery17": "gallery_module", "loft19": "loft_module", "score": "loft_scores_module"},
)
