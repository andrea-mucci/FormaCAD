"""Editable visual hull from three registered silhouettes, with bounded OCCT intersections."""

import os
from pathlib import Path
import tempfile

import cadquery as cq
import contourpy
import numpy as np
from scipy import ndimage as ndi

import formacad.data.observations as observations_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
from formacad.kernel.loft_sections import corners
from formacad.data.mesh_io import check

SCHEMA = "formacad.hull32.v1"


def contours(mask, pitch, spans):
    lines = contourpy.contour_generator(z=np.pad(mask.astype(float), 1)).lines(0.5)
    check(1 <= len(lines) <= 16, "unsupported silhouette complexity")
    lines.sort(key=lambda p: -abs(sections_module.signed(p)))
    rings = []
    for i, line in enumerate(lines):
        p = line[:-1] - 32.5
        check(len(p) >= 6, "unresolved silhouette detail")
        lo, hi = p.min(0), p.max(0)
        if abs(sections_module.signed(p)) >= np.prod(hi - lo) - 0.51:
            p = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]])
        else:
            p = corners(p, 96, tolerance=0.54, minimum=4)
        p = p * pitch
        if i == 0:
            # The two extreme pixels bracket the measured support planes.
            for j, span in enumerate(spans):
                for sign in (-1, 1):
                    boundary = sign * span / 2
                    near = abs(p[:, j] - boundary) <= pitch * 0.51
                    p[near, j] = boundary
        rings.append((p if sections_module.signed(p) > 0 else p[::-1]).tolist())
    return rings


def hidden_plane(arrays, margin=2):
    """A sampled flat patch deep inside every silhouette cannot bound a visual hull."""
    pitch = float(arrays["pitch_mm"])
    p = (arrays["points_mm"] - arrays["center_mm"]) / pitch + 31.5
    distances = []
    for i, mask in enumerate(arrays["mask"]):
        x, y, _ = np.roll(p, -1 - i, axis=1).T
        distances.append(ndi.map_coordinates(ndi.distance_transform_edt(mask), [y, x], order=1))
    hidden = np.min(distances, axis=0) > margin
    n = channel_repair_module.unit(arrays["normals"][hidden])
    if len(n) < 4:
        return False
    offsets = (p[hidden] * n).sum(1)
    planes = np.c_[n.round(4), offsets.round(2)]
    return bool(np.unique(planes, axis=0, return_counts=True)[1].max() >= 4)


def infer(arrays, *, margin=2):
    *_, center, span = observations_module.frame(arrays)
    check(not hidden_plane(arrays, margin), "hidden plane is inconsistent with a visual hull")
    return dict(
        schema=SCHEMA,
        center_mm=center.tolist(),
        scale=[1.0, 1.0, 1.0],
        profiles_mm=[
            contours(m, float(arrays["pitch_mm"]), np.roll(span, -i - 1)[:2])
            for i, m in enumerate(arrays["mask"])
        ],
    )


def build(recipe):
    check(recipe.get("schema") == SCHEMA, "unknown visual hull")
    center = np.asarray(recipe.get("center_mm"), float)
    scale = np.asarray(recipe.get("scale"), float)
    check(
        center.shape == scale.shape == (3,)
        and (abs(center) < 1e6).all()
        and ((scale > 0.001) & (scale < 1000)).all(),
        "invalid frame",
    )
    profiles = recipe.get("profiles_mm")
    check(isinstance(profiles, list) and len(profiles) == 3, "expected three profiles")
    views = []
    for axis, raw in enumerate(profiles):
        check(isinstance(raw, list) and 1 <= len(raw) <= 16, "invalid loops")
        rings = []
        for points in raw:
            check(isinstance(points, list) and 3 <= len(points) <= 96, "invalid contour size")
            p = np.asarray(points, float)
            check(
                p.shape == (len(points), 2)
                and (abs(p) < 1e6).all()
                and sections_module.signed(p) > 1e-9,
                "invalid contour",
            )
            rings.append(p)
        check(sum(map(len, rings)) <= 220, "profile too complex")
        sections_module.disjoint(rings)
        check(
            sections_module.parents(rings) == [None] + [0] * (len(rings) - 1),
            "expected connected silhouette",
        )
        views.append([np.roll(np.c_[p, np.zeros(len(p))], axis + 1, axis=1) * scale for p in rings])
    extent = 1 + max(abs(p).max() for rings in views for p in rings)
    check(extent < 1e6, "oversized hull")
    solid = None
    for axis, rings in enumerate(views):
        v = np.eye(3)[axis] * extent
        wires = [cq.Wire.makePolygon((center + p - v).tolist(), close=True) for p in rings]
        prism = cq.Solid.extrudeLinear(wires[0], wires[1:], tuple(2 * v))
        check(prism.isValid(), "invalid prism")
        solid = prism if solid is None else solid.intersect(prism)
        check(len(solid.Solids()) > 0, "empty intersection")
    solid = solid.clean()
    check(solid.isValid() and solid.Volume() > 0, "invalid intersection")
    sections_module.genus(solid)
    return solid


def export(recipe, path):
    try:
        solid = build(recipe)
    except Exception as exc:
        raise ValueError(f"invalid hull construction: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "part.step"
        solid.exportStep(str(stage))
        opened = channel_repair_module.reopen(stage)
        check(
            sections_module.checked(opened, solid.Volume()) == sections_module.genus(solid),
            "changed STEP",
        )
        os.link(stage, path)
    return opened


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "observations23": "observations_module",
        "repair29": "channel_repair_module",
        "sections23": "sections_module",
    },
)
