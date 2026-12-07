"""Topology-preserving child updates and checked surfaces from neural occupancy."""

import numpy as np
from scipy import ndimage as ndi

import formacad.models.occupancy as occupancy_module
import formacad.kernel.grid as grid_module
from formacad.data.mesh_io import check

# A bit at position 9*z+3*x+y represents a neighbor in the 3x3x3 stencil.
OFFSETS = np.indices((3,) * 3).reshape(3, -1).T - 1
DISTANCE = abs(OFFSETS).sum(1)


def bits(mask):
    return np.uint32(sum(1 << int(i) for i in np.flatnonzero(mask)))


FACE = bits(DISTANCE == 1)
EDGE_FACE = bits((DISTANCE > 0) & (DISTANCE <= 2))
ALL = bits(DISTANCE > 0)
SHIFTS = [(d, bits(a > -1), bits(a < 1)) for d, a in zip((9, 3, 1), OFFSETS.T, strict=True)]


def connected(allowed, required, diagonal):
    """Flood from the lowest required bit, with independent batches per voxel."""
    seen = required & (~required + np.uint32(1))
    for _ in range(26):
        grown = seen.copy()
        for shift, lo, hi in SHIFTS:
            src = grown if diagonal else seen
            grown |= ((src & lo) >> shift) | ((src & hi) << shift)
        grown &= allowed
        if np.array_equal(grown, seen):
            break
        seen = grown
    return (required != 0) & ((seen & required) == required)


def simple(neighbors):
    """One incident material group (6 within N18) and one air group (26 in N26)."""
    air = ~neighbors & ALL
    return connected(neighbors & EDGE_FACE, neighbors & FACE, False) & connected(air, air, True)


def signature(mask):
    """Betti numbers for the face-connected voxel-center complex and exterior air."""
    check(mask.ndim == 3 and mask.dtype == bool, "expected a binary volume")
    parts = ndi.label(mask)[1]
    voids = ndi.label(~np.pad(mask, 1), np.ones((3,) * 3))[1] - 1
    a = mask[1:] & mask[:-1]
    b = mask[:, 1:] & mask[:, :-1]
    c = mask[:, :, 1:] & mask[:, :, :-1]
    ab = a[:, 1:] & a[:, :-1]
    ac = a[:, :, 1:] & a[:, :, :-1]
    bc = b[:, :, 1:] & b[:, :, :-1]
    abc = ab[:, :, 1:] & ab[:, :, :-1]
    count = np.count_nonzero
    chi = (
        count(mask)
        - count(a)
        - count(b)
        - count(c)
        + count(ab)
        + count(ac)
        + count(bc)
        - count(abc)
    )
    return list(map(int, (parts, parts + voids - chi, voids)))


def project(initial, target):
    """Move toward target by reversible digital simple-point flips.

    Eight parity classes keep simultaneous updates outside each other's
    stencil. Exterior voxels are permanently air. Every change is monotone.
    """
    check(
        initial.shape == target.shape
        and initial.ndim == 3
        and initial.dtype == target.dtype == bool,
        "expected matched binary volumes",
    )
    padded = np.pad(initial, 1)
    todo = np.argwhere(initial != target) + 1
    classes = (todo % 2) @ [4, 2, 1]
    groups = [todo[classes == k].T for k in range(8)]
    while True:
        changed = 0
        for k, xyz in enumerate(groups):
            if not xyz.size:
                continue
            z, x, y = xyz
            neighbors = np.zeros(len(z), dtype=np.uint32)
            for i, (a, b, c) in enumerate(OFFSETS):
                neighbors |= padded[z + a, x + b, y + c].astype(np.uint32) << i
            accepted = simple(neighbors)
            padded[tuple(xyz[:, accepted])] ^= True
            changed += int(accepted.sum())
            groups[k] = xyz[:, ~accepted]
        if not changed:
            return padded[1:-1, 1:-1, 1:-1].copy()


def refine(prob, ids, children):
    """Return signed-side occupancy scores in ZXY order and refinement diagnostics."""
    check(
        all(np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all() for x in (prob, children)),
        "invalid probabilities",
    )
    raw = grid_module.materialize(prob.astype(np.float32), ids, children)
    # Smooth small spikes in the target before projection. Keep direct
    # evidence dominant to retain narrow passages and thin walls.
    target = 0.6 * raw + 0.4 * ndi.gaussian_filter(raw, 0.72, mode="nearest")
    coarse = prob >= 0.5
    initial = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    mask = project(initial, target >= 0.5)
    before = signature(coarse)
    check(before == signature(mask), "topology changed during refinement")
    # Prevent an isovertex exactly on a grid center. Rejected flips have low
    # confidence. These output scores are for extraction, not calibration.
    scores = np.where(mask, np.maximum(target, 0.55), np.minimum(target, 0.45))
    return scores, dict(
        topology=before,
        flips=int((mask != initial).sum()),
        blocked=int((mask != (target >= 0.5)).sum()),
    )


def predict(model, arrays):
    prob, info, ids, children = occupancy_module.detail(model, arrays)
    scores, detail = refine(prob, ids, children)
    return scores, {**info, **detail}


def _surface(scores, center, span, subdivide):
    """Extract oriented triangles in physical XYZ and verify lattice topology."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import vtkMarchingCubes

    center, span = np.asarray(center, float), np.asarray(span, float)
    n = len(scores)
    check(n > 0 and scores.shape == (n,) * 3 and np.isfinite(scores).all(), "invalid scores")
    check(
        center.shape == span.shape == (3,)
        and np.isfinite(center).all()
        and np.isfinite(span).all()
        and (span > 0).all(),
        "invalid frame",
    )
    mask = scores >= 0.5
    parts, tunnels, voids = signature(mask)
    check(parts > 0, "empty prediction")
    v = np.where(mask, np.maximum(scores, 0.55), np.minimum(scores, 0.45))
    side = n
    if subdivide:
        # Barycentric samples are material only when the whole incident
        # edge, square or cube is material. This resolves ambiguous cubes
        # in favor of the face-connected center complex.
        for axis in range(3):
            v = np.moveaxis(v, axis, 0)
            w = np.empty((2 * len(v) - 1, *v.shape[1:]), np.float32)
            w[::2] = v
            w[1::2] = np.minimum(v[:-1], v[1:])
            v = np.moveaxis(w, 0, axis)
        n = len(v)
    # VTK uses X-fast samples. Contour material to separate diagonal contacts.
    image = vtkImageData()
    image.SetDimensions(*((n + 2,) * 3))
    values = (np.pad(v.transpose(0, 2, 1), 1) - 0.5).astype(np.float32)
    image.GetPointData().SetScalars(numpy_to_vtk(values.ravel(), deep=True))
    mc = vtkMarchingCubes()
    mc.SetInputData(image)
    mc.ComputeNormalsOff()
    mc.ComputeGradientsOff()
    mc.SetValue(0, 0)
    mc.Update()
    mesh = mc.GetOutput()
    check(mesh.GetNumberOfPolys() > 0, "empty surface")
    xyz = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    xyz = center + ((xyz - 1) / (2 if subdivide else 1) / side + 0.5 / side - 0.5) * span
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    check(len(xyz) - len(faces) // 2 == 2 * (parts + voids - tunnels), "surface Euler mismatch")
    # Validate each closed shell independently, including cavity orientation.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix(
        (np.ones(faces.size), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
        shape=(len(xyz),) * 2,
    )
    count, labels = connected_components(graph, directed=False)
    check(count == parts + voids, "surface shell count mismatch")
    check_shells(xyz, faces, labels, voids)
    return xyz[faces]


def check_shells(xyz, faces, labels, voids):
    """Check directed edge pairing and one closed link cycle at every vertex."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Each directed edge identifies its starting corner. Crossing an edge
    # and stepping to the next corner on the neighboring face rotates about
    # that same vertex. A pinched vertex contributes multiple cycles.
    n = len(xyz)
    u = faces.ravel().astype(np.int64)
    v = np.roll(faces, -1, axis=1).ravel().astype(np.int64)
    directed = u * n + v
    order = np.argsort(directed)
    keys = directed[order]
    check((np.diff(keys) > 0).all(), "duplicate directed edge")
    reverse = v * n + u
    where = np.searchsorted(keys, reverse)
    check(where.max() < len(keys) and np.array_equal(keys[where], reverse), "open surface")
    opposite = order[where]
    successor = opposite - opposite % 3 + (opposite + 1) % 3
    graph = coo_matrix(
        (np.ones(len(u), np.uint8), (np.arange(len(u)), successor)), shape=(len(u),) * 2
    )
    check(
        connected_components(graph, directed=False, return_labels=False) == n, "nonmanifold vertex"
    )
    check(np.unique(u).size == n, "unused vertex")
    a, b, c = (xyz[faces] - xyz.mean(0)).transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    check((np.linalg.norm(cross, axis=1) > 0).all(), "degenerate face")
    vol = np.bincount(labels[faces[:, 0]], weights=np.einsum("ij,ij->i", a, cross))
    check(np.isfinite(vol).all() and (vol != 0).all(), "zero or invalid volume")
    check(np.count_nonzero(vol < 0) == voids, "surface orientation mismatch")


def surface(scores, center, span):
    """Return checked XYZ triangles, retrying ambiguous lattice cells on a subdivision."""
    try:
        return _surface(scores, center, span, False)
    except ValueError as exc:
        if str(exc) not in ("surface Euler mismatch", "surface shell count mismatch"):
            raise
        return _surface(scores, center, span, True)


def write_stl(path, triangles_mm):
    """Write checked surface output in mm and reject float32 vertex collapse."""
    from pathlib import Path
    import struct

    tri = np.asarray(triangles_mm, float)
    check(
        tri.ndim == 3 and tri.shape[1:] == (3, 3) and len(tri) > 0 and np.isfinite(tri).all(),
        "invalid triangles",
    )
    vertices = np.unique(tri.reshape(-1, 3), axis=0)
    encoded = vertices.astype("<f4")
    check(
        np.isfinite(encoded).all() and len(np.unique(encoded, axis=0)) == len(vertices),
        "STL vertex precision loss",
    )
    data = np.zeros(
        len(tri), dtype=[("normals", "<f4", 3), ("vertices", "<f4", (3, 3)), ("flags", "<u2")]
    )
    data["vertices"] = tri
    a, b, c = data["vertices"].astype(float).transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    length = np.linalg.norm(normal, axis=1)
    check((length > 0).all(), "STL degenerate face")
    data["normals"] = normal / length[:, None]
    with Path(path).open("xb") as f:
        f.write(b"FormaCAD preview, millimetres".ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        f.write(data.tobytes())


if __name__ == "__main__":
    import argparse
    import json
    import os
    from pathlib import Path
    import formacad.data.observations as observations_module

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with np.load(args.input, allow_pickle=False) as arrays:
        _, _, _, center, span = observations_module.frame(arrays)
        scores, info = predict(occupancy_module.load(args.weights), arrays)
    mesh = surface(scores, center, span)
    write_stl(args.output, mesh)
    print(
        json.dumps(
            dict(
                **info,
                triangles=len(mesh),
                warning="Preview only. Check coverage, self-intersections and wall thickness before printing.",
            ),
            indent=2,
        )
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "field28": "occupancy_module",
        "grid28": "grid_module",
        "observations23": "observations_module",
    },
)
