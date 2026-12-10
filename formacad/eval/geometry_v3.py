"""Geometry controls use only two triangle soups. Never expose this score at inference."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from vtkmodules.vtkCommonCore import mutable, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator

from formacad.data import camera
from formacad.eval import scan_frame
from formacad.kernel import program
from formacad.kernel.axial_program import require


LIMIT_MM = 1.5


def _offsets(src, dst):
    """Sample vertices, edge midpoints and centroids against continuous triangles."""
    points = vtkPoints()
    points.SetData(numpy_to_vtk(np.ascontiguousarray(dst.reshape(-1, 3)), deep=True))
    cells = vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(np.arange(dst.size // 3, dtype=np.int64), deep=True))
    mesh = vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(cells)
    locator = vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    mid = (src + np.roll(src, 1, axis=1)) / 2
    probes = np.unique(
        np.vstack((src.reshape(-1, 3), mid.reshape(-1, 3), src.mean(axis=1))), axis=0
    )
    closest = np.empty_like(probes)
    cid, sid, d2 = mutable(0), mutable(0), mutable(0.0)
    xyz = [0.0, 0.0, 0.0]
    for i, point in enumerate(probes):
        locator.FindClosestPoint(point, xyz, cid, sid, d2)
        closest[i] = xyz
    return closest - probes


def spread(target, moved):
    """Bound surface distance and the common directional displacement span in mm.

    A 2 mm diameter change moves opposite walls by 1 mm each. A floor that moves
    1 mm has no corresponding opposite displacement. Project onto a fixed bank
    of unit directions to measure both with the same physical threshold.

    For span use the smaller of the two directed estimates. Near a floor, points
    can snap sideways onto a wall in one direction, inflating the apparent span.
    Always retain the larger single distance so a missing wall cannot disappear.
    This is a sampled proxy, sensitive to tessellation and residual registration.
    """
    target, moved = (np.asarray(shape, float) for shape in (target, moved))
    for tri in (target, moved):
        require(
            tri.ndim == 3 and tri.shape[1:] == (3, 3) and len(tri) > 0 and np.isfinite(tri).all(),
            "invalid mesh",
        )
    # One half of the 5^3 lattice excludes zero and antipodal duplicates.
    axes = np.indices((5, 5, 5)).reshape(3, -1).T[63:] - 2
    axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
    distances, widths = [], []
    for src, dst in ((target, moved), (moved, target)):
        offsets = np.vstack((_offsets(src, dst), np.zeros((1, 3))))
        distances.append(np.linalg.norm(offsets, axis=1).max())
        widths.append(np.ptp(offsets @ axes.T, axis=0).max())
    return float(max(*distances, min(widths)))


def paired(target, moved):
    center = scan_frame._center(target)
    pitch = (max(np.ptp(target, axis=(0, 1))) + 8) / 126
    if np.max(abs(moved - center)) > 64 * pitch:
        return 0, 0, None
    frame = dict(center_mm=center, pitch_mm=pitch)
    return (
        *scan_frame.blocks(camera.render(target, frame), camera.render(moved, frame)),
        spread(target, moved),
    )


def geometry(target, draft):
    matrix, shift = scan_frame.register(target, draft)
    two, three, error = paired(target, draft @ matrix.T + shift)
    return two, three, int(error is not None and error <= LIMIT_MM)


def grade(truth, code, target_tri):
    result = dict(executable=0, exact=0, complete=0, geometry=0, geometry3=0, geometry_v3=0)
    if code is None:
        return result
    try:
        shape = program.build(code)
        result["executable"] = 1
    except Exception as exc:
        return dict(result, failure=type(exc).__name__)
    if truth is not None:
        try:
            diff = scan_frame.errors(truth, code)
            result["exact"] = int(diff is not None)
            if scan_frame.close(diff):
                with TemporaryDirectory() as tmp:
                    program.reopen(shape, Path(tmp) / "check.step")
                result["complete"] = 1
        except Exception as exc:
            result["typed_failure"] = type(exc).__name__
    try:
        result["geometry"], result["geometry3"], result["geometry_v3"] = geometry(
            target_tri, program.tessellate(shape)
        )
    except Exception as exc:
        result["geometry_failure"] = type(exc).__name__
    return result
