"""Bounded conversion of reviewed static museum scans into closed training shells."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import formacad.data.mesh_worker as mesh_worker_module
import formacad.data.topology_intake as topology_intake_module
import formacad.data.spline_intake as spline_intake_module
from formacad.data.mesh_io import check


def shell(tri):
    """Drop duplicate facets and negligible detached debris. Never weld gaps."""
    check(np.isfinite(tri).all() and abs(tri).max() <= 1e6, "invalid coordinates")
    tri = tri.astype("<f4").astype(float)
    tri[tri == 0] = 0
    packed = tri.reshape(-1, 3).copy().view("V24").ravel()
    vertices, ids = np.unique(packed, return_inverse=True)
    f = ids.reshape(-1, 3)
    _, keep = np.unique(np.sort(f, axis=1).copy().view("V24").ravel(), return_index=True)
    duplicate = len(f) - len(keep)
    if duplicate:
        check(duplicate <= 0.01 * len(f), "excess duplicate faces")
        keep.sort()
        tri, f = tri[keep], f[keep]
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(len(vertices),) * 2)
    n, labels = connected_components(graph, directed=False)
    discarded = 0.0
    if n > 1:
        groups = labels[f[:, 0]]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        sums = np.bincount(groups, weights=area)
        discarded = float(1 - sums.max() / sums.sum())
        check(discarded < 0.005, "substantial detached surfaces")
        tri = tri[groups == sums.argmax()]
    return tri, dict(duplicates=duplicate, components=int(n), discarded_area_fraction=discarded)


def convert(raw):
    tri, stats = shell(spline_intake_module.triangles(raw))
    v, f, before = mesh_worker_module.inspect(tri, orient_input=True)
    for target in (3000, 8000):
        try:
            reduced = (
                mesh_worker_module.simplify(v, f, target, quadric=True) if len(f) > target else tri
            )
            after = mesh_worker_module.inspect(reduced, orient_input=True)[2]
            check(mesh_worker_module.close(before, after), "topology, bounds, area or volume drift")
            return topology_intake_module.binary(reduced), dict(stats, before=before, after=after)
        except ValueError:
            if target == 8000:
                raise


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "geometry": "mesh_worker_module",
        "intake24": "topology_intake_module",
        "intake25": "spline_intake_module",
    },
)
