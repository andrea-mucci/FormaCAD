"""Apply section prediction to registered Gen-22 observations without source triangles."""

import numpy as np
import torch

import formacad.inspect.topology as topology_module
from formacad.data.mesh_io import check


def frame(arrays):
    p, n, c, d, m, pitch = (
        np.asarray(arrays[k])
        for k in ("points_mm", "normals", "center_mm", "depth_mm", "mask", "pitch_mm")
    )
    check(
        p.ndim == 2
        and p.shape == n.shape
        and p.shape[1] == 3
        and 5 <= len(p) <= 65536
        and c.shape == (3,)
        and d.shape == m.shape == (3, 64, 64)
        and m.dtype == bool
        and pitch.shape == ()
        and pitch > 0,
        "invalid registered observations",
    )
    check(all(np.isfinite(v).all() for v in (p, n, c, d[m], pitch)), "nonfinite observation")
    # Estimate a symmetric box from point extrema and positive depth extrema.
    check(m.any((1, 2)).all(), "empty view")
    span = 2 * np.maximum(np.abs(p - c).max(0), np.where(m, d, -np.inf).max((1, 2)))
    check((span > 0).all() and (span <= 64 * pitch).all(), "incompatible point and view frames")
    normals = n * span
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    check((length > 0).all(), "missing outward normals")
    offsets = ((np.arange(62) + 0.5) / 62 - 0.5)[:, None] * span / pitch
    pixels = np.rint(31.5 + offsets).astype(int).clip(0, 63)
    front = []
    for axis in range(3):
        i, j = (axis + 1) % 3, (axis + 2) % 3
        image = np.where(m[axis], d[axis] / span[axis] + 0.5, -np.inf)
        view = image[np.ix_(pixels[:, j], pixels[:, i])]
        front.append(view.T if i < j else view)
    return (p - c) / span + 0.5, normals / length, front, c, span


def features(arrays):
    return topology_module.features(*frame(arrays)[:3])


def predict(model, arrays):
    return topology_module.profiles(model, torch.from_numpy(features(arrays))[None])


def review(weights, arrays, recipe):
    pairs = topology_module.unpack(
        predict(topology_module.load(weights), arrays)["network"][0].numpy()
    )
    result = dict(predicted_sections=pairs, advisory_only=True)
    if recipe is not None:
        floor = recipe["levels"][recipe["floor_index"]]
        expected = [
            [1, len(recipe["openings"]) if z >= floor else 0] for z in topology_module.HEIGHTS
        ]
        result.update(
            loft_sections=expected,
            inspect_sections=[
                i for i, (a, b) in enumerate(zip(pairs, expected, strict=True)) if a != b
            ],
        )
    return result


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"t": "topology_module"})
