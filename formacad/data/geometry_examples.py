"""Synthetic upright solids with variable wall thickness and one or two openings."""

import numpy as np
from scipy.spatial import Delaunay
from formacad.data.mesh_io import targets, check

KINDS = ("solid", "cavity", "through", "double_cavity", "double_through")


def design(i, test=False):
    rng = np.random.default_rng([2101, int(test), i])
    kind = KINDS[i % 5]
    blind = kind.endswith("cavity")
    double = kind.startswith("double")
    thin = bool((i // 5) % 2 and not double and kind != "solid")
    n = 40
    angle = np.arange(n) * 2 * np.pi / n
    rays = np.stack((np.cos(angle), np.sin(angle)), 1)
    scale = rng.uniform(18, 45)
    height = rng.uniform(0.75, 3.4) * scale
    floor = rng.uniform(0.012, 0.2) if blind else 0.0
    levels = np.unique(np.r_[np.linspace(0, 1, 7), floor])
    idx = int(np.searchsorted(levels, floor))
    harmonic = int(rng.choice([3, 5] if test else [2, 4, 6]))
    wave = rng.uniform(0, 0.075 if double else 0.14)
    phase = rng.uniform(0, 2 * np.pi)
    stretch = rng.uniform(0.90, 1.1) if double else rng.uniform(0.8, 1.2)
    taper = rng.uniform(-0.12, 0.12) if double else rng.uniform(-0.33, 0.33)
    bulge = rng.uniform(-0.05, 0.10) if double else rng.uniform(-0.14, 0.22)
    size = 1 + taper * (levels - 0.5) + bulge * np.sin(np.pi * levels)
    drift = rng.uniform(-0.07, 0.07, 2) * levels[:, None]
    radii = 1 + wave * np.cos(harmonic * angle + phase)
    outer = scale * (drift[:, None] + size[:, None, None] * rays * radii[:, None] * [1, stretch])
    ratio = float(
        1 - np.exp(rng.uniform(np.log(0.014), np.log(0.09))) if thin else rng.uniform(0.44, 0.87)
    )
    holes = []
    if double:
        ratio = float(rng.uniform(0.19, 0.32))
        phi = rng.uniform(0, np.pi)
        delta = np.array([np.cos(phi), np.sin(phi)]) * rng.uniform(0.39, 0.46)
        holes = [
            scale
            * (
                drift[idx:, None]
                + size[idx:, None, None] * (sign * delta + ratio * rays) * [1, stretch]
            )
            for sign in (-1, 1)
        ]
    elif kind != "solid":
        holes = [scale * drift[idx:, None] * (1 - ratio) + outer[idx:] * ratio]
    recipe = dict(
        schema="formacad.loft19.v1",
        height_mm=float(height),
        levels=levels.tolist(),
        floor_index=idx,
        outer=outer.tolist(),
        openings=[h.tolist() for h in holes],
        source=dict(local_order=[0, 1, 2], origin_in_permuted_mm=[0.0, 0.0, 0.0]),
    )
    return recipe, dict(
        operation=kind, thin=thin, harmonic=harmonic, ratio=ratio if holes else 0.0, floor=floor
    )


def cap(out, holes):
    # For these contained smooth loops the unconstrained triangulation can be
    # clipped by face centroids. The subsequent closed-manifold check is mandatory.
    p = np.concatenate([out, *holes])
    faces = p[Delaunay(p[:, :2]).simplices]
    centers = faces[:, :, :2].mean(1)

    def contains(loop):
        x, y = loop[:, :2].T
        a, b = np.roll(x, 1), np.roll(y, 1)
        u, v = centers.T[:, :, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            hits = ((y > v) != (b > v)) & (u < x + (v - y) * (a - x) / (b - y))
        return hits.sum(1) % 2 == 1

    keep = contains(out)
    for hole in holes:
        keep &= ~contains(hole)
    result = faces[keep]
    # Delaunay may bridge an indentation. Check boundary parity and fall back
    # to an explicitly trimmed planar face when a contour edge is absent.
    expected = {
        tuple(sorted((tuple(x), tuple(y))))
        for loop in [out, *holes]
        for x, y in zip(loop, np.roll(loop, -1, axis=0), strict=True)
    }
    actual = set()
    for face in result:
        for x, y in zip(face, np.roll(face, -1, axis=0), strict=True):
            actual.symmetric_difference_update([tuple(sorted((tuple(x), tuple(y))))])
    if actual != expected:
        import cadquery as cq

        def wire(loop):
            return cq.Wire.makePolygon([tuple(row) for row in loop], close=True)

        face = cq.Face.makeFromWires(wire(out), [wire(h) for h in holes])
        check(face.isValid(), "invalid planar cap")
        vertices, indices = face.tessellate(0.01)
        result = np.asarray([v.toTuple() for v in vertices])[np.asarray(indices)]
        if np.cross(result[0, 1] - result[0, 0], result[0, 2] - result[0, 0])[2] < 0:
            result = result[:, ::-1]
    return result


def mesh(r):
    z = np.asarray(r["levels"]) * r["height_mm"]

    def stack(p, levels):
        a = np.asarray(p)
        return np.concatenate(
            (a, np.broadcast_to(levels[:, None, None], a.shape[:2] + (1,))), axis=2
        )

    outer = stack(r["outer"], z)
    idx = r["floor_index"]
    holes = [stack(h, z[idx:]) for h in r["openings"]]
    faces = [
        cap(outer[-1], [h[-1] for h in holes]),
        cap(outer[0], [] if idx else [h[0] for h in holes])[:, ::-1],
    ]
    for j, family in enumerate([outer, *holes]):
        a, b = family[:-1].reshape(-1, 3), family[1:].reshape(-1, 3)
        c, d = [np.roll(q, -1, axis=1).reshape(-1, 3) for q in (family[:-1], family[1:])]
        side = np.concatenate((np.stack((a, c, d), 1), np.stack((a, d, b), 1)))
        faces.append(side[:, ::-1] if j else side)
        if idx and j:
            faces.append(cap(family[0], []))
    return np.concatenate(faces)


def example(i, test=False):
    r, label = design(i, test)
    _, arrays = targets(mesh(r))
    return r, label, arrays
