"""Predict occupancy at arbitrary unit-box queries from points and registered depths."""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import torch
from torch import nn

import formacad.data.observations as observations_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.field26.v1"
WIDTH = 24


class Model(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(WIDTH, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
        )


def grid(side=32):
    u = (np.arange(side) + 0.5) / side
    return np.stack(np.meshgrid(u, u, u, indexing="ij"), -1)[..., [1, 2, 0]]


def evidence(points, normals, front, q):
    # Estimate signed tangent distances and reliability across two neighborhoods.
    d, i = cKDTree(points).query(q, k=min(len(points), 12))
    n = normals[i]
    residual = ((q[:, None] - points[i]) * n).sum(-1)
    features = [(residual[:, :5] <= 0).mean(1), d[:, 0], residual[:, 0]]
    for count in (5, 12):
        dist = d[:, :count]
        r = residual[:, :count]
        w = 1 / (0.0001 + dist**2)
        w /= w.sum(1, keepdims=True)
        mean = (w * r).sum(1)
        features.extend(
            [
                mean,
                np.sqrt((w * (r - mean[:, None]) ** 2).sum(1)),
                (w * (r <= 0)).sum(1),
                np.linalg.norm((w[..., None] * n[:, :count]).sum(1), axis=1),
                dist[:, -1],
            ]
        )
    # Sort distances over camera axes so the same weights handle rotated observations.
    depth = []
    for axis, plane in enumerate(front):
        i, j = (
            (q[:, [k for k in range(3) if k != axis]] * len(plane))
            .astype(int)
            .clip(0, len(plane) - 1)
            .T
        )
        depth.append(
            [
                np.clip(image[i, j] - q[:, axis], -0.25, 0.25)
                for image in (plane, ndi.minimum_filter(plane, 3), ndi.maximum_filter(plane, 3))
            ]
        )
    depth = np.asarray(depth)
    features.extend([np.all(depth[:, 0] >= 0, axis=0), np.min(abs(depth[:, 0]), axis=0)])
    features.extend(np.sort(depth, axis=0).reshape(9, len(q)))
    return np.stack(features, 1).astype(np.float32)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA, "wrong occupancy checkpoint")
    model = Model()
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def predict(model, arrays):
    """Return 32 cubed occupancy probabilities ordered Z, X, Y at cell centres."""
    obs = observations_module.frame(arrays)
    x = evidence(*obs[:3], grid().reshape(-1, 3))
    probs = model(torch.from_numpy(x)).sigmoid().reshape(32, 32, 32).numpy()
    check(np.isfinite(probs).all(), "nonfinite field")
    return probs


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"observations23": "observations_module"})
