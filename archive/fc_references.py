"""Hand-specified edit oracles for eight pinned FreeCAD samples.

Their nominal dimensions and Boolean intent are transcribed from the original
documents. These checks exercise only the named edits to the upstream design.
They do not validate downstream CAM placements or FEM behaviour.
"""

import hashlib
import json
import math
from pathlib import Path

CUBES = {
    "boxtest.fcstd": 10,
    "boxtest1.fcstd": 3,
    "dressuptest.FCStd": 10,
    "box.FCStd": 10,
    "box_frequency.FCStd": 10,
    "box_static.FCStd": 10,
}
CASES = set(CUBES) | {"OpHelix_v0-21.FCStd", "test_adaptive.fcstd"}


def _variants(name):
    # Use direct OCCT constructors with analytical volumes, independently of
    # both importers, the generated graph, and the editable feature compiler.
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from .geometry import _cut

    def box(x, y, z, w, d, h):
        return BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), w, d, h).Shape()

    if name in CUBES:
        s = CUBES[name]
        yield {"Box_Length": s + 2}, box(0, 0, 0, s + 2, s, s), (s + 2) * s * s
        yield {"Box_Height": s + 3}, box(0, 0, 0, s, s, s + 3), s * s * (s + 3)
    elif name == "OpHelix_v0-21.FCStd":
        for patch, r, h in (({"Cylinder_Radius": 2}, 2, 10), ({"Box_Height": 12}, 3, 12)):
            blank = box(0, 0, 0, 10, 10, h)
            axis = gp_Ax2(gp_Pnt(5, 5, 5), gp_Dir(0, 0, 1))
            tool = BRepPrimAPI_MakeCylinder(axis, r, 10).Shape()
            yield patch, _cut(blank, tool), 100 * h - math.pi * r * r * (h - 5)
    elif name == "test_adaptive.fcstd":
        for patch, h, d in (({"Box_Height": 12}, 12, 5), ({"Box002_Width": 7}, 10, 7)):
            # Unite both blocks before cutting the rectangular opening. The
            # source tree instead cuts the right block and then joins them.
            union = BRepAlgoAPI_Fuse(box(0, 5, 0, 15, 15, h), box(15, 0, 0, 25, 25, 5))
            if not union.IsDone():
                raise ValueError("failed reference union")
            yield patch, _cut(union.Shape(), box(25, 10, -1, 5, d, 7)), 225 * h + 3125 - 25 * d


def edits(source: Path, root: Path):
    """Return paths relative to root. Match pinned revisions even if files were copied."""
    source = Path(source)
    inventory = Path(__file__).resolve().parents[1] / "results/sources/inventory.jsonl"
    known = {
        r["sha256"]: Path(r["path"]).name
        for r in map(json.loads, inventory.read_text().splitlines())
        if r["source"] == "freecad" and Path(r["path"]).name in CASES
    }
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    name = known.get(digest)
    if name is None:
        return []
    import cadquery as cq

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    result = []
    for i, (patch, raw, volume) in enumerate(_variants(name)):
        shape = cq.Shape.cast(raw)
        if (
            not shape.isValid()
            or len(shape.Solids()) != 1
            or not math.isclose(shape.Volume(), volume, rel_tol=1e-10)
        ):
            raise ValueError(f"invalid reference for {name} edit {i}")
        path = root / f"fc-{digest[:16]}-edit-{i}.brep"
        if path.exists():
            raise FileExistsError(path)
        shape.exportBrep(str(path))
        result.append(dict(set=patch, reference=path.name))
    return result
