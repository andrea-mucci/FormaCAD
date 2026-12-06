"""Pointwise plane evidence and connected patch proposals from oriented observations."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
from torch import nn

import formacad.data.sources as sources_module

SCHEMA = "formacad.segment31.v1"
SCALES = (12, 48, 128)
WIDTH = 8 * len(SCALES)


def model():
    return nn.Sequential(
        nn.Linear(WIDTH, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1)
    )


def load(path, *, root=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    sources_module.check(state.get("schema") == SCHEMA, "wrong segmentation checkpoint")
    if root is not None:
        key = sources_module.digest((root / "bounded/index.jsonl").read_bytes())
        sources_module.check(key in state["protected_indexes"], "unprotected evaluation release")
    net = model()
    net.load_state_dict(state["model"])
    sources_module.check(
        all(torch.isfinite(p).all() for p in net.parameters()), "nonfinite segmentation weights"
    )
    return net.eval()


def frame(points_mm, normals):
    p, n = map(lambda a: np.asarray(a, dtype=float), (points_mm, normals))
    sources_module.check(
        p.ndim == 2 and p.shape[1] == 3 and n.shape == p.shape and 16 <= len(p) <= 65536,
        "expected paired 3D samples",
    )
    sources_module.check(np.isfinite(p).all() and np.isfinite(n).all(), "nonfinite samples")
    p = p - p.mean(0)
    scale = np.sqrt((p * p).sum() / len(p))
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    sources_module.check(
        scale > 0 and np.isfinite(scale) and np.all((lengths > 0) & np.isfinite(lengths)),
        "degenerate samples",
    )
    return p / scale, n / lengths


def features(points_mm, normals):
    """Neighbor support at increasing radii, invariant to translation, rotation and scale."""
    p, n = frame(points_mm, normals)
    tree = cKDTree(p)
    output = np.empty((len(p), WIDTH), np.float32)
    for start in range(0, len(p), 2048):
        s = slice(start, start + 2048)
        dist, ix = tree.query(p[s], k=min(len(p), max(SCALES) + 1))
        ix = ix[:, 1:]
        angle = np.linalg.norm(n[ix] - n[s, None, :], axis=2)
        offset = abs(np.einsum("ijk,ik->ij", p[ix] - p[s, None, :], n[s]))
        values = []
        for k in SCALES:
            a, b = angle[:, :k], offset[:, :k]
            values.extend(
                [dist[:, min(k, len(p) - 1)], np.log1p(100 * a.mean(1)), np.log1p(100 * b.mean(1))]
            )
            for tol in (0.001, 0.01, 0.04, 0.10, 0.20):
                values.append(((a < tol) & (b < 0.12 * tol)).mean(1))
        output[s] = np.column_stack(values)
    return output


@torch.inference_mode()
def planar(model, points_mm, normals):
    """One plane-membership score per point, without source triangles or metadata."""
    return model(torch.from_numpy(features(points_mm, normals))).flatten().sigmoid().numpy()


def regions(points_mm, normals, probabilities, *, minimum=12):
    """Group nearby confident points with compatible oriented planes. -1 is unassigned."""
    p, n = frame(points_mm, normals)
    score = np.asarray(probabilities)
    sources_module.check(
        score.shape == (len(p),) and np.all((score >= 0) & (score <= 1)) and minimum >= 1,
        "invalid segmentation",
    )
    dist, ix = cKDTree(p).query(p, 13)
    a = np.repeat(np.arange(len(p)), 12)
    b = ix[:, 1:].ravel()
    delta = p[b] - p[a]
    use = (
        (score[a] >= 0.5)
        & (score[b] >= 0.5)
        & (dist[:, 1:].ravel() < 0.35)
        & (np.linalg.norm(n[a] - n[b], axis=1) < 0.12)
    )
    for side in (a, b):
        use &= abs(np.einsum("ij,ij->i", delta, n[side])) < 0.018
    graph = coo_matrix((np.ones(use.sum()), (a[use], b[use])), shape=(len(p), len(p)))
    _, labels = connected_components(graph, directed=False)
    counts = np.bincount(labels, weights=score >= 0.5)
    order = np.argsort(-counts, kind="stable")
    keep = order[counts[order] >= minimum]
    mapping = np.full(len(counts), -1)
    mapping[keep] = np.arange(len(keep))
    return np.where(score >= 0.5, mapping[labels], -1)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"o": "sources_module"})
