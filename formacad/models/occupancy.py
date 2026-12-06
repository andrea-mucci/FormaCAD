"""Local 128³ sampling around uncertain boundaries of a registered 64³ field."""

import numpy as np
from scipy import ndimage as ndi
import torch

import formacad.models.spatial_field as spatial_field_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.field28.v1"
BUDGET = 12288


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA, "wrong occupancy checkpoint")
    model = spatial_field_module.Model()
    model.load_state_dict(state["model"])
    return model.eval()


def check_release(weights, root):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA, "wrong occupancy checkpoint")
    if state.get("private"):
        key = sources_module.digest((root / "bounded/index.jsonl").read_bytes())
        check(key in state.get("protected_indexes", []), "unprotected evaluation release")


def select(prob):
    mask = prob >= 0.5
    band = ndi.binary_dilation(mask) ^ ndi.binary_erosion(mask)
    uncertain = abs(prob - 0.5) < 0.35
    ids = np.flatnonzero(band | uncertain)
    # Prefer both uncertain centers and disagreement with nearby material.
    mean = ndi.uniform_filter(prob, 3, mode="nearest")
    score = 1 - 2 * abs(prob - 0.5) + abs(prob - mean) + 0.15 * band
    return ids[np.argsort(-score.ravel()[ids], kind="stable")[:BUDGET]]


def child_xyz(ids):
    zxy = np.column_stack(np.unravel_index(ids, (64,) * 3))
    offsets = np.indices((2,) * 3).reshape(3, -1).T
    q = (2 * zxy[:, None] + offsets + 0.5) / 128
    return q.reshape(-1, 3)[:, [1, 2, 0]]


@torch.inference_mode()
def children(model, obs, ids):
    q = child_xyz(ids)
    scores = np.empty(len(q), np.float32)
    for start in range(0, len(q), spatial_field_module.CHUNK):
        s = slice(start, start + spatial_field_module.CHUNK)
        x = torch.from_numpy(spatial_field_module.evidence(*obs, q[s]))
        scores[s] = model(x).sigmoid().flatten().numpy()
    check(np.isfinite(scores).all(), "nonfinite child scores")
    return scores.reshape(-1, 2, 2, 2)


def regularize(prob):
    # Isolated samples in either phase can break a narrow channel. Blend
    # toward local evidence without globally forcing a component count.
    near = ndi.gaussian_filter(prob, 0.64, mode="nearest")
    blended = 0.30 * prob + 0.70 * near
    mask = blended >= 0.5
    for phase in (True, False):
        ids, n = ndi.label(mask == phase)
        sizes = np.bincount(ids.ravel(), minlength=n + 1)
        tiny = (ids > 0) & (sizes[ids] <= 4)
        if phase:
            blended[tiny] = np.minimum(blended[tiny], 0.35)
        else:
            blended[tiny] = np.maximum(blended[tiny], 0.65)
    return blended


def refine(model, obs, base):
    ids = select(base)
    fine = children(model, obs, ids)
    fused = base.copy()
    fused.ravel()[ids] = 0.25 * base.ravel()[ids] + 0.75 * fine.mean((1, 2, 3))
    prob = regularize(fused)
    info = dict(
        base_side=64,
        local_side=128,
        parent_budget=BUDGET,
        refined_parents=len(ids),
        child_queries=fine.size,
        mixed_parents=int(((fine.min((1, 2, 3)) < 0.5) & (fine.max((1, 2, 3)) >= 0.5)).sum()),
        fusion_flips=int(((base >= 0.5) != (fused >= 0.5)).sum()),
        regularization_flips=int(((prob >= 0.5) != (fused >= 0.5)).sum()),
    )
    return prob, info, ids, fine, fused


def detail(model, arrays):
    """Return 64³ scores, diagnostics, C-flat parent IDs and N×2×2×2 child scores (ZXY)."""
    obs = observations_module.frame(arrays)[:3]
    base = spatial_field_module.infer({"field": model}, obs, 64)["field"]
    return refine(model, obs, base)[:4]


def predict(model, arrays):
    return detail(model, arrays)[:2]


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "field27": "spatial_field_module",
        "observations23": "observations_module",
        "organic16": "sources_module",
    },
)
