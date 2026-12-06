"""Predict coarse horizontal section topology from surface samples and three depth maps."""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import torch
from torch import nn

from formacad.data.mesh_io import BINARY_LIMIT, check, depth_views

SCHEMA = "formacad.topology23.v1"
HEIGHTS = (np.arange(8) + 0.5) / 8
SIDE = 32
WIDTH = 18
MODES = ("points", "views")


def normalized(triangles):
    t = np.asarray(triangles, dtype=float)
    check(
        t.ndim == 3 and t.shape[1:] == (3, 3) and 4 <= len(t) <= BINARY_LIMIT,
        "expected bounded triangles",
    )
    lo, hi = t.min((0, 1)), t.max((0, 1))
    check(np.isfinite(t).all() and (hi - lo > 1e-8).all(), "invalid mesh bounds")
    return (t - lo) / (hi - lo)


def counts(image):
    # The padded border ensures a single exterior background component.
    foreground = ndi.label(image)[1]
    background = ndi.label(~np.pad(image, 1), np.ones((3, 3)))[1]
    return [min(3, foreground), min(3, background - 1)]


def reference(triangles):
    """Evaluation only. Closed input, with parity taken just above exact facet ties."""
    from formacad.eval.loft_scores import intercepts

    t = normalized(triangles)
    low, high = t[:, :, 2].min(1), t[:, :, 2].max(1)
    ys = (np.arange(128) + 0.5) / 128
    out = []
    for z in HEIGHTS:
        y, x = intercepts(t[(low <= z) & (high > z)], z, ys)
        events = np.zeros((128, 129), np.uint8)
        np.bitwise_xor.at(events, (y, np.searchsorted(ys, x)), 1)
        out.append(counts(np.bitwise_xor.accumulate(events[:, :128], axis=1).astype(bool)))
    return out


def describe(mask):
    def areas(image, background):
        labels, _ = ndi.label(image, np.ones((3, 3)) if background else None)
        sizes = np.bincount(labels.ravel(), minlength=2)
        sizes[0] = 0
        if background:
            sizes[labels[0, 0]] = 0
        sizes = np.sort(sizes)[::-1]
        return [
            *np.sqrt(np.pad(sizes[:4], (0, max(0, 4 - len(sizes))))) / SIDE,
            *(min(6, np.count_nonzero(sizes >= n)) / 3 for n in (1, 4, 12)),
        ]

    return [
        *areas(mask, False),
        *areas(~np.pad(mask, 1), True),
        mask.mean(),
        ndi.binary_erosion(mask).mean(),
        *np.array(counts(ndi.binary_closing(np.pad(mask, 2)))) / 3,
    ]


def point_masks(points, normals):
    # Five nearest outward tangent planes vote on material at each query.
    u = (np.arange(SIDE) + 0.5) / SIDE
    q = np.stack(np.meshgrid(HEIGHTS, u, u, indexing="ij"), -1)[..., [1, 2, 0]].reshape(-1, 3)
    _, i = cKDTree(points).query(q, k=5)
    inside = ((q[:, None] - points[i]) * normals[i]).sum(-1) <= 0
    return (inside.sum(1) >= 3).reshape(8, SIDE, SIDE)


def view_masks(front):
    # Each plane is indexed by the two remaining axes in XYZ order.
    # Empty rays have depth -inf. Intersection is only an upper-bound estimate.
    u = (np.arange(SIDE) + 0.5) / SIDE
    x, y, z = np.meshgrid(u, u, HEIGHTS, indexing="ij")
    i, j, k = [np.floor(v * 62).astype(int) for v in (x, y, z)]
    visible = (x <= front[0][j, k]) & (y <= front[1][i, k]) & (z <= front[2][i, j])
    return visible.transpose(2, 0, 1)


def features(points, normals, front):
    """Encode registered unit-frame observations. Empty depth rays use negative infinity."""
    points, normals, front = (np.asarray(a, dtype=float) for a in (points, normals, front))
    check(
        points.ndim == 2
        and points.shape == normals.shape
        and points.shape[1] == 3
        and 5 <= len(points) <= 65536
        and np.isfinite(points).all()
        and np.isfinite(normals).all(),
        "invalid oriented samples",
    )
    check(
        front.shape == (3, 62, 62)
        and (np.isfinite(front) | np.isneginf(front)).all()
        and np.isfinite(front).any((1, 2)).all(),
        "invalid depth maps",
    )
    masks = [point_masks(points, normals), view_masks(front)]
    return np.asarray([[describe(m) for m in bank] for bank in masks], np.float32)


def observe(triangles):
    """Simulate sensors from already screened triangles. No slice labels enter inference."""
    t = normalized(triangles)
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(cross, axis=1)
    check(area.sum() > 0, "empty surface")
    rng = np.random.default_rng(23)
    i = rng.choice(len(t), 8192, p=area / area.sum())
    p = (rng.dirichlet(np.ones(3), len(i))[:, :, None] * t[i]).sum(1)
    normals = cross[i] / area[i, None]
    d, m, _ = depth_views(t, dict(center_mm=[0.5] * 3, extent_mm=[1.0] * 3))
    d = np.where(m, d + 0.5, -np.inf)[:, 1:-1, 1:-1]
    return features(p, normals, [d[0].T, d[1], d[2].T])


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        w = 48
        self.project = nn.Linear(WIDTH, w)
        self.position = nn.Parameter(torch.randn(1, 8, w) * 0.05)
        self.kind = nn.Parameter(torch.randn(1, 2, 1, w) * 0.05)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                w, 4, 2 * w, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            ),
            2,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 8))

    def forward(self, x, present):
        check(present.any(1).all().item(), "at least one modality required")
        valid = present[:, :, None, None]
        tokens = self.project(torch.where(valid, x, 0.0)) + self.position + self.kind
        y = self.encoder(
            tokens.flatten(1, 2), src_key_padding_mask=~present.repeat_interleave(8, 1)
        )
        pooled = (
            torch.where(valid, y.reshape_as(tokens), 0.0).sum(1) / present.sum(1)[:, None, None]
        )
        return self.head(pooled).reshape(len(x), 8, 2, 4)


def unpack(ids):
    return np.stack([ids // 4, ids % 4], axis=-1).tolist()


def checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA, "incompatible topology weights")
    return state


def baseline(path):
    return unpack(np.asarray(checkpoint(path)["modal"]))


def load(path):
    model = Model()
    model.load_state_dict(checkpoint(path)["model"])
    return model.eval()


@torch.inference_mode()
def predict(model, triangles, modalities=MODES):
    check(modalities and set(modalities) <= set(MODES), "invalid modalities")
    mask = torch.tensor([[k in modalities for k in MODES]])
    x = torch.from_numpy(observe(triangles))[None]
    return model(x, mask)[0].argmax(-1).tolist()


@torch.inference_mode()
def profiles(model, x):
    predictions = {}
    for i, k in enumerate(MODES):
        # Direct heuristic uses unsmoothed connected counts in each proxy.
        # Areas give positive entries for the four largest regions.
        proxy = x[:, i]
        predictions[k + "_proxy"] = 4 * (proxy[:, :, :4] > 0).sum(-1).clamp_max(3) + (
            proxy[:, :, 7:11] > 0
        ).sum(-1).clamp_max(3)
    for k, mask in (("points", [True, False]), ("views", [False, True]), ("network", [True, True])):
        pairs = model(x, torch.tensor(mask).expand(len(x), 2)).argmax(-1)
        predictions[k] = pairs[:, :, 0] * 4 + pairs[:, :, 1]
    return predictions


def predict_all(model, triangles):
    x = torch.from_numpy(observe(triangles))[None]
    return {k: unpack(v[0].numpy()) for k, v in profiles(model, x).items()}
