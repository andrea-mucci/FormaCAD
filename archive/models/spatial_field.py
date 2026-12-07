"""Bounded-memory local material prediction with opposing surface evidence."""

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

import formacad.models.section_field as section_field_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.field27.v1"
WIDTH = 36
CHUNK = 16384


class Model(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(WIDTH, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1)
        )


def evidence(points, normals, front, q):
    x = section_field_module.evidence(points, normals, front, q)
    d, ids = cKDTree(points).query(q, k=min(len(points), 20))
    n = normals[ids]
    residual = ((q[:, None] - points[ids]) * n).sum(-1)
    alignment = (n * n[:, :1]).sum(-1)
    extra = []
    # Keep inner and outer tangent planes separate across a thin wall.
    for group in [alignment > 0.75, alignment < -0.5]:
        w = group / (0.0001 + d * d)
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        mean = (w * residual).sum(1)
        nearest = np.where(group, d, 1.0).min(1)
        extra.extend(
            [
                group.mean(1),
                nearest,
                mean,
                np.sqrt((w * (residual - mean[:, None]) ** 2).sum(1)),
                (w * (residual <= 0)).sum(1),
            ]
        )
    extra.extend([residual[:, 0] / (0.003 + d[:, 0]), np.median(residual[:, :5], axis=1)])
    out = np.column_stack([x, *extra]).astype(np.float32)
    # Express small signed distances at approximately the grid scale.
    out[:, [1, 2, 4, 5, 7, 9, 10, 12, 14, *range(15, 24), 25, 26, 27, 30, 31, 32, 35]] *= 20
    return out


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA, "wrong occupancy checkpoint")
    model = Model()
    model.load_state_dict(state["model"])
    return model.eval()


def check_release(weights, root):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA, "wrong occupancy checkpoint")
    if state.get("private"):
        index = sources_module.digest((root / "bounded/index.jsonl").read_bytes())
        check(
            index in state.get("protected_indexes", []),
            "evaluation release was not protected during adaptation",
        )


@torch.inference_mode()
def infer(models, obs, side):
    check(type(side) is int and side in (32, 64), "expected side 32 or 64")
    q = section_field_module.grid(side).reshape(-1, 3)
    chunks = {k: [] for k in models}
    for i in range(0, len(q), CHUNK):
        x = torch.from_numpy(evidence(*obs, q[i : i + CHUNK]))
        for k, m in models.items():
            chunks[k].append(m(x).sigmoid().flatten().numpy())
    result = {k: np.concatenate(v).reshape((side,) * 3) for k, v in chunks.items()}
    check(all(np.isfinite(v).all() for v in result.values()), "nonfinite field")
    return result


def predict(model, arrays, side=64):
    """Z, X, Y cell centers in the registered Gen-25 observation box."""
    return infer({"model": model}, observations_module.frame(arrays)[:3], side)["model"]


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "field26": "section_field_module",
        "observations23": "observations_module",
        "organic16": "sources_module",
    },
)
