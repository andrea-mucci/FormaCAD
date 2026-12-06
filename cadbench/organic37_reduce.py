"""Greedy quadric contraction with local link and face-normal checks."""

import numpy as np

from .organic16_mesh import check


def normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def placements(v, q, edges):
    a, b = edges.T
    Q = q[a] + q[b]
    mid = (v[a] + v[b]) / 2
    # Prefer the edge midpoint in directions unconstrained by incident planes.
    h = Q[:, :3, :3]
    damping = np.trace(h, axis1=1, axis2=2)[:, None] * 1e-7
    best = np.linalg.solve(
        h + damping[:, :, None] * np.eye(3), (mid * damping - Q[:, :3, 3])[:, :, None]
    )[:, :, 0]
    options = np.stack([best, v[a], v[b], mid], axis=1)
    delta = options - mid[:, None]
    p = np.concatenate([options, np.ones((*options.shape[:2], 1))], axis=2)
    cost = np.einsum("nki,nij,nkj->nk", p, Q, p) + damping * np.sum(delta**2, axis=2)
    # Bound distant intersections of nearly parallel planes.
    length2 = ((v[a] - v[b]) ** 2).sum(1)
    cost[:, 0] = np.where((delta[:, 0] ** 2).sum(1) > length2, cost[:, 3] + 1, cost[:, 0])
    idx = cost.argmin(1)
    return options[np.arange(len(a)), idx], cost.min(1) + damping[:, 0] * length2


def contract(tri, budget):
    """Input must already be checked as one oriented closed manifold."""
    origin = tri.mean((0, 1))
    span = np.ptp(tri, axis=(0, 1)).max()
    v, ids = np.unique(((tri - origin) / span).reshape(-1, 3), axis=0, return_inverse=True)
    f = ids.reshape(-1, 3)
    n = normals(v, f)
    area = np.linalg.norm(n, axis=1)
    n /= area[:, None]
    planes = np.column_stack([n, -(n * v[f[:, 0]]).sum(1)])
    outer = np.einsum("ni,nj,n->nij", planes, planes, area)
    q = np.zeros((len(v), 4, 4))
    for col in f.T:
        np.add.at(q, col, outer)
    while len(f) > budget:
        check(len(f) > 4, "cannot reduce tetrahedron")
        normal = normals(v, f)
        # Each edge occurs once in this direction.
        edges = np.column_stack([f.ravel(), np.roll(f, -1, axis=1).ravel()])
        edges = edges[edges[:, 0] < edges[:, 1]]
        points, cost = placements(v, q, edges)
        stars = [set() for _ in v]
        neighbors = [set() for _ in v]
        for i, (a, b, c) in enumerate(f.tolist()):
            stars[a].add(i)
            stars[b].add(i)
            stars[c].add(i)
            neighbors[a].update((b, c))
            neighbors[b].update((a, c))
            neighbors[c].update((a, b))
        busy = set()
        remap = np.arange(len(v))
        count = 0
        for j in np.argsort(cost, kind="stable"):
            a, b = edges[j]
            if a in busy or b in busy or len(neighbors[a] & neighbors[b]) != 2:
                continue
            keep = list(stars[a] ^ stars[b])
            local = f[keep]
            xyz = v[local]
            xyz[(local == a) | (local == b)] = points[j]
            new = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            old = normal[keep]
            if np.any(
                (new * old).sum(1)
                <= 0.1 * np.linalg.norm(old, axis=1) * np.linalg.norm(new, axis=1)
            ):
                continue
            # No other contraction in this batch may touch the affected stars.
            busy.update(neighbors[a] | neighbors[b])
            remap[b] = a
            v[a] = points[j]
            q[a] += q[b]
            count += 1
            if len(f) - 2 * count <= budget:
                break
        check(count, "no admissible contractions")
        f = remap[f]
        f = f[(f != np.roll(f, 1, axis=1)).all(1)]
    return v[f] * span + origin
