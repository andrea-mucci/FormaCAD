"""Bounded, single-file converter for reviewed browser meshes."""

from pathlib import Path
import sys

if __name__ == "__main__" and not __package__:
    # The subprocess runs in isolated mode with a scratch working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import formacad.data.topology_intake as topology_intake_module
import formacad.data.mesh_io as mesh_io_module
from formacad.data.mesh_io import check

MAX_INPUT = 1_340_000
TARGET = 8000


def read(raw, suffix):
    if suffix == ".stl" and len(raw) >= 84:
        n = int.from_bytes(raw[80:84], "little")
        if len(raw) == 84 + 50 * n:
            check(4 <= n <= MAX_INPUT, "facet limit")
            dtype = np.dtype([("normal", "<f4", 3), ("xyz", "<f4", (3, 3)), ("attr", "<u2")])
            return np.frombuffer(raw, offset=84, dtype=dtype)["xyz"].astype(float)
    return mesh_io_module.read_mesh(raw, suffix)


def components(a, b, n):
    graph = coo_matrix((np.ones(len(a), np.uint8), (a, b)), shape=(n, n))
    return connected_components(graph, directed=False, return_labels=False)


def orient(f, n):
    """Solve winding parity using two graph nodes per face (keep or flip)."""
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    edges = np.minimum(a, b) * n + np.maximum(a, b)
    check(len(edges) % 2 == 0, "open mesh")
    left, right = edges.argsort().reshape(-1, 2).T
    check(
        np.array_equal(edges[left], edges[right]) and (np.diff(edges[left]) > 0).all(),
        "open or nonmanifold edge",
    )
    # Adjacent faces that traverse their edge in the same direction must
    # take opposite choices. A connected orientable shell has two solutions.
    i = 2 * (left // 3)
    j = 2 * (right // 3) + (a[left] == a[right])
    graph = coo_matrix(
        (np.ones(2 * len(i), np.uint8), (np.r_[i, i + 1], np.r_[j, j ^ 1])), shape=(2 * len(f),) * 2
    )
    count, labels = connected_components(graph, directed=False)
    check(count == 2 and (labels[::2] != labels[1::2]).all(), "separate or nonorientable shells")
    return labels[1::2] == labels[0]


def inspect(tri, *, orient_input=False):
    """Check directed edge twins and one incident fan per vertex in packed arrays."""
    check(len(tri) >= 4 and np.isfinite(tri).all() and abs(tri).max() <= 1e6, "invalid coordinates")
    v, ids = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    f = ids.reshape(-1, 3)
    n = len(v)
    span = np.ptp(v, axis=0)
    check(span.min() > 1e-6, "flat mesh")
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    check((area > span.max() ** 2 * 1e-14).all(), "degenerate triangle")
    if orient_input:
        mask = orient(f, n)
        signed = np.einsum("ij,ij->i", tri[:, 0] - v.min(0), cross)
        if np.where(mask, -signed, signed).sum() < 0:
            mask = ~mask
        f[mask] = f[mask, ::-1]
        tri[mask] = tri[mask, ::-1]
        cross[mask] *= -1
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    keys = a * n + b
    order = keys.argsort()
    sorted_keys = keys[order]
    check((np.diff(sorted_keys) > 0).all(), "repeated directed edge")
    twin = (b * n + a).argsort()
    check(np.array_equal(sorted_keys, (b * n + a)[twin]), "open mesh")
    # Each flattened index represents one triangle corner. Cross its outgoing
    # edge, then advance one corner to stay at the same geometric vertex.
    next_corner = 3 * (twin // 3) + (twin + 1) % 3
    check(components(order, next_corner, len(a)) == n, "nonmanifold vertex")
    check(components(a, b, n) == 1, "separate components")
    volume = float(np.einsum("ij,ij->", tri[:, 0] - v.min(0), cross) / 6)
    check(volume > 0, "nonpositive signed volume")
    return (
        v,
        f,
        dict(
            faces=len(f),
            euler=n - len(f) // 2,
            volume=volume,
            area=float(area.sum() / 2),
            span=span.tolist(),
        ),
    )


def simplify(vertices, faces, target, *, quadric=False):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(vertices, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(faces.astype(np.int64).ravel(), deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    if quadric:
        dec = vtk.vtkQuadricDecimation()
        dec.VolumePreservationOn()
    else:
        dec = vtk.vtkDecimatePro()
        dec.PreserveTopologyOn()
        dec.SplittingOff()
        dec.BoundaryVertexDeletionOff()
    dec.SetInputData(poly)
    dec.SetTargetReduction(1 - target / len(faces))
    dec.Update()
    result = dec.GetOutput()
    check(result.GetNumberOfPolys() > 0, "empty simplification")
    v = vtk_to_numpy(result.GetPoints().GetData())
    ids = vtk_to_numpy(result.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return v[ids].astype("<f4").astype(float)


def close(before, after):
    return (
        after["euler"] == before["euler"]
        and after["faces"] <= 32000
        and abs(after["area"] / before["area"] - 1) < 0.03
        and abs(after["volume"] / before["volume"] - 1) < 0.03
        and np.allclose(after["span"], before["span"], rtol=0.02, atol=0)
    )


def convert(raw, suffix):
    tri = read(raw, suffix).astype("<f4").astype(float)
    tri[np.abs(tri) < 1e-10] = 0.0
    vertices, faces, before = inspect(tri, orient_input=True)
    if len(tri) <= TARGET:
        result, after = tri, before
    else:
        for target, quadric in ((TARGET, False), (24000, False), (16000, True)):
            if len(tri) <= target:
                result, after = tri, before
                break
            try:
                result = simplify(vertices, faces, target, quadric=quadric)
                after = inspect(result, orient_input=True)[2]
                if quadric:
                    after["method"] = "quadric"
                check(close(before, after), "excessive simplification change")
            except ValueError:
                if quadric:
                    raise
                continue
            break
    mesh_io_module.inspect(result)
    return topology_intake_module.binary(result), dict(before=before, after=after)


if __name__ == "__main__":
    import json
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (90, 95))
    resource.setrlimit(resource.RLIMIT_AS, (6 * 1024**3, 6 * 1024**3))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        raw, metrics = convert(Path("input").read_bytes(), sys.argv[1])
    except (ValueError, OverflowError, IndexError, MemoryError) as exc:
        Path("refused").write_text(str(exc)[:200] or type(exc).__name__)
        sys.exit(2)
    Path("derived.stl").write_bytes(raw)
    Path("metrics.json").write_text(json.dumps(metrics, allow_nan=False))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"intake24": "topology_intake_module", "mesh": "mesh_io_module"}
)
