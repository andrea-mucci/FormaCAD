"""Post-selection surface fidelity on registered triangle soups."""

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import reference, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator


def _surface(triangles):
    tri = np.asarray(triangles, dtype=np.float64)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not np.isfinite(tri).all():
        raise ValueError("expected finite (n,3,3) triangles")
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    keep = areas > 0
    if not keep.any() or not np.isfinite(areas.sum()):
        raise ValueError("expected a surface with finite positive area")
    return tri[keep], areas[keep]


def _sample(tri, areas, n):
    # Stratify across total area so a large facet and its subdivisions have
    # comparable weight. Keep the same reference samples for paired candidates.
    rng = np.random.default_rng(33)
    cumulative = np.cumsum(areas)
    positions = (np.arange(n) + rng.random(n)) / n
    cells = tri[np.searchsorted(cumulative / cumulative[-1], positions)]
    u, v = rng.random((2, n, 1))
    s = np.sqrt(u)
    return (1 - s) * cells[:, 0] + s * ((1 - v) * cells[:, 1] + v * cells[:, 2])


def _distances(points, target):
    vertices = vtkPoints()
    vertices.SetData(numpy_to_vtk(target.reshape(-1, 3), deep=True))
    faces = vtkCellArray()
    faces.SetData(
        3,
        numpy_to_vtkIdTypeArray(np.arange(vertices.GetNumberOfPoints(), dtype=np.int64), deep=True),
    )
    mesh = vtkPolyData()
    mesh.SetPoints(vertices)
    mesh.SetPolys(faces)
    locator = vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    cell, sub, squared = reference(-1), reference(-1), reference(0.0)
    nearest = [0.0] * 3
    out = np.empty(len(points))
    for i, point in enumerate(points):
        locator.FindClosestPoint(point, nearest, cell, sub, squared)
        if int(cell) < 0:
            raise ValueError("surface lookup failed")
        out[i] = float(squared)
    if not np.isfinite(out).all() or np.any(out < 0):
        raise ValueError("invalid triangle distance")
    return np.sqrt(out)


def score(reference, candidate, *, samples=4096):
    """Equal directional weights. All lengths are fractions of the reference diagonal."""
    if type(samples) is not int or not 1 <= samples <= 1_000_000:
        raise ValueError("expected 1 to 1000000 samples per direction")
    truth, a = _surface(reference)
    proposal, b = _surface(candidate)
    origin = truth.min(axis=(0, 1))
    diagonal = np.linalg.norm(truth.max(axis=(0, 1)) - origin)
    if not np.isfinite(diagonal) or diagonal <= 0:
        raise ValueError("invalid reference extent")
    truth = (truth - origin) / diagonal
    proposal = (proposal - origin) / diagonal
    if not np.isfinite(proposal).all():
        raise ValueError("invalid normalized candidate")
    missed = _distances(_sample(truth, a, samples), proposal)
    added = _distances(_sample(proposal, b, samples), truth)
    pooled = np.concatenate((missed, added))
    precision = float(np.mean(added <= 0.01))
    recall = float(np.mean(missed <= 0.01))
    return dict(
        samples=samples,
        mean=float(np.mean(pooled)),
        p95=float(np.quantile(pooled, 0.95)),
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    )
