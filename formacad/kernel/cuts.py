"""Local, replayable through cuts from empty rays inside a measured silhouette."""

import copy
import os
import re
import tempfile
from pathlib import Path

import cadquery as cq
import numpy as np
from scipy import ndimage

import formacad.solvers.hull_edits as hull_edits_module
import formacad.cli.hull_generation as hull_generation_module
import formacad.solvers.hull as hull_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.cuts33.v1"


def openings(arrays, predicted):
    """Only cut where an entire ray is observed empty and mostly filled by the prior."""
    for axis, mask in enumerate(arrays["mask"]):
        labels, n = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
        for i in range(1, n + 1):
            hole = labels == i
            if hole.sum() < 6 or predicted[axis][hole].mean() < 0.7:
                continue
            # Avoid islands and diagonally connected, ambiguous contours.
            if not np.array_equal(ndimage.binary_fill_holes(hole), hole):
                continue
            try:
                rings = hull_module.contours(hole, float(arrays["pitch_mm"]), [np.inf, np.inf])
            except ValueError:
                continue
            if len(rings) == 1:
                offset = np.roll(arrays["center_mm"], -axis - 1)[:2]
                yield dict(axis=axis, loop_mm=(np.asarray(rings[0]) + offset).tolist())


def subtract(solid, cuts):
    check(isinstance(cuts, list) and 1 <= len(cuts) <= 12, "expected one to twelve cuts")
    box = solid.BoundingBox()
    for cut in cuts:
        axis = cut.get("axis")
        check(type(axis) is int and 0 <= axis < 3, "invalid cut axis")
        p = np.asarray(cut.get("loop_mm"), float)
        check(
            p.ndim == 2
            and p.shape[1] == 2
            and 3 <= len(p) <= 96
            and (abs(p) < 1e6).all()
            and sections_module.signed(p) > 1e-9,
            "invalid cut",
        )
        sections_module.disjoint([p])
        lo = (box.xmin, box.ymin, box.zmin)[axis] - 1
        hi = (box.xmax, box.ymax, box.zmax)[axis] + 1
        xyz = np.roll(np.c_[p, np.full(len(p), lo)], axis + 1, axis=1)
        wire = cq.Wire.makePolygon(xyz.tolist(), close=True)
        tool = cq.Solid.extrudeLinear(wire, [], tuple(np.eye(3)[axis] * (hi - lo)))
        check(tool.isValid(), "invalid cutting prism")
        old = solid.Volume()
        solid = solid.cut(tool)
        check(
            len(solid.Solids()) == 1 and solid.isValid() and 0 < solid.Volume() < old,
            "cut split the part or removed no material",
        )
    return solid


def rebuild(recipe, path):
    if recipe.get("schema") != SCHEMA:
        return hull_generation_module.rebuild(recipe, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        try:
            base = hull_generation_module.rebuild(recipe["base"], Path(tmp) / "base.step")
            solid = subtract(base, recipe["cuts"])
            stage = Path(tmp) / "part.step"
            solid.exportStep(str(stage))
            opened = channel_repair_module.reopen(stage)
            check(
                sections_module.checked(opened, solid.Volume()) == sections_module.genus(solid),
                "changed STEP",
            )
        except Exception as exc:
            raise ValueError(f"cannot rebuild local cuts: {exc}") from exc
        os.link(stage, path)
        return opened


def propose(recipe, text, previous=None):
    text = " ".join(text.lower().strip().rstrip(".!?").split())
    if recipe.get("schema") != SCHEMA or text in ("undo", "undo that"):
        return hull_edits_module.propose(recipe, text, previous)
    m = re.fullmatch(
        r"(increase|decrease) cut ([1-9][0-9]?) by ([0-9]{1,2}(?:[.][0-9]{1,2})?)%", text
    )
    check(m, "specify a numbered cut and percentage")
    direction, index, percent = m.groups()
    check(
        int(index) <= len(recipe["cuts"]) and 0 < float(percent) <= 50, "invalid cut or percentage"
    )
    revised = copy.deepcopy(recipe)
    cut = revised["cuts"][int(index) - 1]
    p = np.asarray(cut["loop_mm"])
    center = (p.max(0) + p.min(0)) / 2
    factor = 1 + float(percent) * (1 if direction == "increase" else -1) / 100
    cut["loop_mm"] = (center + factor * (p - center)).tolist()
    return revised


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "edit32": "hull_edits_module",
        "generate32": "hull_generation_module",
        "hull32": "hull_module",
        "repair29": "channel_repair_module",
        "sections23": "sections_module",
    },
)
