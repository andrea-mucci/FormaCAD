"""Generate upright lobed training and evaluation solids without external assets."""

import numpy as np
import formacad.models.edit_generator as edit_generator_module
from formacad.data.mesh_io import targets


def mesh(r):
    z = np.array(r["levels"]) * r["height_mm"]

    def stack(p, levels):
        a = np.array(p)
        return np.concatenate([a, np.broadcast_to(levels[:, None, None], a.shape[:2] + (1,))], 2)

    outer = stack(r["outer"], z)
    faces = []

    def bridge(a, b):
        for i in range(len(a)):
            faces.extend([[a[i - 1], a[i], b[i]], [a[i - 1], b[i], b[i - 1]]])

    def disk(a):
        c = a.mean(0)
        for i in range(len(a)):
            faces.append([c, a[i - 1], a[i]])

    for a, b in zip(outer[:-1], outer[1:], strict=True):
        bridge(a, b)
    if r["openings"]:
        f = r["floor_index"]
        inner = stack(r["openings"][0], z[f:])
        for a, b in zip(inner[:-1], inner[1:], strict=True):
            bridge(b, a)
        bridge(outer[-1], inner[-1])
        if f:
            disk(inner[0])
            disk(outer[0][::-1])
        else:
            bridge(inner[0], outer[0])
    else:
        disk(outer[-1])
        disk(outer[0][::-1])
    return np.asarray(faces)


def design(i, test=False):
    rng = np.random.default_rng([2020, int(test), i])
    harmonic = int(rng.choice([3, 5] if test else [2, 4, 6]))
    t = edit_generator_module.LEVELS[:, None]
    angle = edit_generator_module.ANGLES - rng.uniform(0, 2 * np.pi) - t * rng.uniform(-0.25, 0.25)
    radius = 1 + rng.uniform(-0.32, 0.32) * (t - 0.5) + rng.uniform(-0.18, 0.24) * np.sin(np.pi * t)
    radii = radius * (
        1
        + rng.uniform(0.05, 0.14) * np.cos(harmonic * angle)
        + rng.uniform(-0.13, 0.13) * np.cos(2 * angle)
    )
    frame = dict(
        origin=[0.0, 0.0, 0.0], scale=float(rng.uniform(14, 42)), height=float(rng.uniform(32, 92))
    )
    ratio = float(rng.uniform(0.52, 0.86))
    kind = edit_generator_module.KINDS[i % 3]
    return edit_generator_module.recipe(frame, kind, radii, ratio), ratio, harmonic


def example(i, test=False):
    r, ratio, harmonic = design(i, test)
    _, arrays = targets(mesh(r))
    return r, ratio, harmonic, arrays


def radial_target(r, frame):
    # Intersect rays from the observed XY midpoint with the true polygon edges.
    p = (np.asarray(r["outer"]) - frame["origin"][:2]) / frame["scale"]
    edge = np.roll(p, -1, axis=1) - p

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    det = cross(edit_generator_module.RAYS[:, None, :], edge[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        t = cross(p, edge)[:, None] / det
        u = cross(p[:, None], edit_generator_module.RAYS[:, None, :]) / det
    radius = np.where((u >= -1e-8) & (u <= 1 + 1e-8) & (t > 0), t, np.inf).min(-1)
    if not np.isfinite(radius).all():
        raise ValueError("ray misses reference ring")
    return radius


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"g": "edit_generator_module"})
