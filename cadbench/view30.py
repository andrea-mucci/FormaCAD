"""Rebuild thicker versions of recovered synthetic tubes and compare them offline."""

import argparse
import json
import os
from pathlib import Path

from . import loft19_eval, organic16 as o, repair29, sweeps29, tube30_step, view29
from .generate28 import read
from .organic16_mesh import check


def example(base, index, dest):
    folder = base / f"case-{index:03}"
    source = read(folder / "learned/recipe.json")
    score = read(folder / "score.json")["learned"]
    before = repair29.reopen(folder / "learned/part.step")
    r = dict(source, thickness_ratio=source["thickness_ratio"] * 1.25)
    dest.mkdir()
    after = tube30_step.export(r, dest / "edited.step")
    o.write(dest / "edited.json", r)
    tri = sweeps29.mesh(sweeps29.recipe(index, True))
    overlap = loft19_eval.compare(tri, {"fit": loft19_eval.triangles(before)}, 96)["fit"]["iou"]
    check(abs(overlap - score["iou"]) < 1e-5, "mismatched example or ring control")
    return dict(
        name=("Loop" if index % 2 == 0 else "Arc") + f" {index}",
        key=str(index),
        iou=overlap,
        waves=r["waves"],
        gain=100 * (after.Volume() / before.Volume() - 1),
        parts=[
            view29.display(t)
            for t in (tri, loft19_eval.triangles(before), loft19_eval.triangles(after))
        ],
    )


def render(base, indices, output):
    check(indices and len(set(indices)) == len(indices), "choose distinct examples")
    output.mkdir(parents=True)
    rows = [example(base, i, output / str(i)) for i in indices]
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    html = (scripts / "view30.html").read_text()
    for k in ("canvas", "controls"):
        html = html.replace("/*" + k + "*/", (scripts / f"view-{k}.js").read_text())
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (output / "examples.html").write_text(html.replace("/*data*/", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("indices", type=int, nargs="+")
    args = parser.parse_args()
    os.umask(0o077)
    render(args.base, args.indices, args.output)
