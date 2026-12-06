"""Turn the existing learned occupancy field into an editable faceted proposal."""

import numpy as np
from scipy import ndimage as ndi
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkImageData
from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D

from . import field28, observations23, organic37
from .organic16_mesh import check


def contour(prob, center, span):
    check(np.shape(prob) == (64,) * 3, "invalid occupancy")
    return surface(prob, center, span, 0.85)


def surface(prob, center, span, sigma):
    """Extract at native cell centres with a caller-selected smoothing width."""
    p = np.asarray(prob, float)
    center, span = np.asarray(center, float), np.asarray(span, float)
    check(p.shape in ((32,) * 3, (64,) * 3) and ((p >= 0) & (p <= 1)).all(), "invalid occupancy")
    check(
        center.shape == span.shape == (3,)
        and np.isfinite([center, span]).all()
        and (span > 0).all(),
        "invalid frame",
    )
    # ZXY cell centers to VTK's X-fastest storage. Pad outside the observation box.
    smooth = ndi.gaussian_filter(np.pad(p.transpose(0, 2, 1), 2), sigma, mode="constant")
    # Avoid corner hits at the isovalue, including after conversion to float.
    smooth = np.where(smooth >= 0.5, np.maximum(smooth, 0.5001), np.minimum(smooth, 0.4999))
    grid = vtkImageData()
    grid.SetDimensions(*smooth.shape)
    grid.GetPointData().SetScalars(numpy_to_vtk(smooth.ravel(), deep=True))
    extractor = vtkFlyingEdges3D()
    extractor.SetInputData(grid)
    extractor.SetValue(0, 0.5)
    extractor.Update()
    mesh = extractor.GetOutput()
    check(mesh.GetNumberOfPolys() > 0, "empty predicted surface")
    coords = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return center + ((coords[faces] - 1.5) / len(p) - 0.5) * span


def predict(model, arrays, budget=768):
    *_, center, span = observations23.frame(arrays)
    prob, _ = field28.predict(model, arrays)
    # The topology check only protects the predicted surface in this mode.
    return organic37.infer(contour(prob, center, span), budget)
