"""Build a local comparison of registered references, neural surfaces and STEP decisions."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from . import grid28, loft19_eval, loft26, repair29, view24
from .benchmark28 import digest, inventory
from .generate28 import read
from .organic16_mesh import check


def display(tri):
    """Reduce large browser payloads only after scoring the original surfaces."""
    if len(tri) <= 45000:
        return view24.packed(tri)
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray
    from vtkmodules.vtkFiltersCore import vtkDecimatePro

    points, ids = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    vertices = vtkPoints()
    vertices.SetData(numpy_to_vtk(points, deep=True))
    faces = vtkCellArray()
    faces.SetData(3, numpy_to_vtkIdTypeArray(ids.astype(np.int64), deep=True))
    poly = vtkPolyData()
    poly.SetPoints(vertices)
    poly.SetPolys(faces)
    decimate = vtkDecimatePro()
    decimate.SetInputData(poly)
    decimate.SetTargetReduction(1 - 45000 / len(tri))
    decimate.PreserveTopologyOn()
    decimate.SplittingOff()
    decimate.Update()
    mesh = decimate.GetOutput()
    check(mesh.GetNumberOfPolys() > 0, "empty display mesh")
    points = vtk_to_numpy(mesh.GetPoints().GetData())
    ids = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return view24.packed(points[ids])


def example(name, root, index, field, cad):
    item = grid28.cohort(root)[index]
    project, tri = grid28.source(root, item)
    field_case = field / f"case-{index:03}"
    folder = cad / (f"case-{index:03}" if root else item)
    surface = read(field_case.with_suffix(".json"))
    check(read(folder / "complete.json")["files"] == inventory(folder), "changed CAD case")
    row = read(folder / "score.json")
    check(project == surface["project"] == row["project"], "different projects")
    f, c = (read(d / "manifest.json") for d in (field, cad))
    check(
        f["index"] == c["index"] == (digest(root / "bounded/index.jsonl") if root else None)
        and f["weights"] == c["weights"][-1],
        "different release or field",
    )
    path = field_case.with_suffix(".npz")
    check(digest(path) == surface["sha256"], "changed surface")
    with np.load(path, allow_pickle=False) as src:
        mesh = src["triangles_mm"]
    check(len(mesh) == surface["triangles"], "inconsistent surface")
    solid = None
    if row["choice"]:
        shape = repair29.reopen(folder / "part.step")
        recipe = read(folder / "recipe.json")
        solid = (
            loft26.replay_mesh(shape, recipe)[0]
            if recipe.get("schema") == loft26.SCHEMA
            else loft19_eval.triangles(shape)
        )
    return dict(
        name=name,
        key=name,
        choice=row["choice"],
        genus=row["genus"],
        field=surface["metrics"].get("surface"),
        cad=row["scores"].get("selected"),
        parts=[display(t) if t is not None and len(t) else None for t in (tri, mesh, solid)],
    )


def render(rows, output):
    check(rows, "no examples")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    html = (scripts / "view29.html").read_text()
    for k in ("canvas", "controls"):
        html = html.replace("/*" + k + "*/", (scripts / f"view-{k}.js").read_text())
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html.replace("/*data*/", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        type=Path,
        help="local JSON list with name, root (null for demo), index, field and cad",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    render(
        [
            example(
                r["name"],
                Path(r["root"]) if r["root"] else None,
                r["index"],
                Path(r["field"]),
                Path(r["cad"]),
            )
            for r in read(args.config)
        ],
        args.output,
    )
