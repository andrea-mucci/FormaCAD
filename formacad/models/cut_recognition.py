"""Classify visible circular cut profiles. No automatic edit or dimensional inference."""

import numpy as np
from scipy import ndimage, spatial
import torch
from torch import nn

from formacad.models import checkpoint
from formacad.data import camera

LIMIT = 3
WIDTH = 10


def located_regions(obs, *, sigma=0.0):
    """Left-to-right components on the recessed cap. Only the two Z images are used."""
    camera.validate_observation(obs)
    if "negative_mask" not in obs:
        raise ValueError("opposing views required")
    front = obs["mask"][2]
    rear = obs["negative_mask"][2]
    depth = obs["depth_mm"][2]
    grid = np.indices(front.shape).reshape(2, -1).T
    hull = spatial.ConvexHull(grid[(front | rear).ravel()])
    interior = np.all(grid @ hull.equations[:, :2].T + hull.equations[:, 2] < -1, axis=1).reshape(
        front.shape
    )
    # Fit the dominant top plane. Reject recessed returns before computing floor levels.
    matrix = np.column_stack((grid, np.ones(len(grid))))
    keep = front & (depth >= np.median(depth[front]) - 1)
    for _ in range(2):
        plane = np.linalg.lstsq(matrix[keep.ravel()], depth[keep], rcond=None)[0]
        gap = (matrix @ plane).reshape(front.shape) - depth
        keep = front & (np.abs(gap) < max(0.5, 3.5 * sigma))
    deep = front & (gap > max(0.7, 4 * sigma))
    void = camera.shared_void(front, rear) if sigma else ~front & ~rear
    labels, n = ndimage.label(interior & (deep | void), structure=np.ones((3, 3)))
    result = []
    for i in range(1, n + 1):
        mask = labels == i
        area = int(mask.sum())
        if area < 5:
            continue
        y, x = np.nonzero(mask)
        levels = gap[mask & deep]
        quantiles = np.percentile(levels, [10, 25, 50, 75, 90]) / 30 if levels.size else np.zeros(5)
        # Is there a densely occupied floor? A sloping side wall rarely has one.
        samples = np.sort(levels)
        counts = np.searchsorted(samples, samples + max(0.65, 4 * sigma)) - np.arange(len(samples))
        peak = int(counts.max(initial=0)) / area
        radius = float(obs["pitch_mm"]) * np.sqrt(area / np.pi)
        result.append(
            (
                x.mean(),
                [
                    radius / 10,
                    area / 100,
                    (~rear[mask]).mean(),
                    len(levels) / area,
                    peak,
                    *quantiles,
                ],
                y.mean(),
            )
        )
    result.sort()
    tokens = np.asarray([v for _, v, _ in result], dtype=np.float32).reshape(-1, WIDTH)
    pixels = np.asarray([(x, y) for x, _, y in result]).reshape(-1, 2)
    xy = obs["center_mm"][:2] + (pixels - 31.5) * float(obs["pitch_mm"])
    return tokens, xy


def regions(obs):
    return located_regions(obs)[0]


def solve(tokens, prior=None, *, sigma=0.0):
    """Use joint misses to detect breakthrough and supported floor levels for shoulders."""
    labels = []
    margins = []
    for i, row in enumerate(tokens):
        _, _, _, fraction, peak, low, *_, high = map(float, row)
        missing = 1 - fraction
        through = missing > 0.12
        evidence = peak if through else (high - low) * 30
        threshold = 0.22 if through else max(1.1, 4 * sigma)
        stepped = evidence > threshold
        margin = min(abs(missing - 0.12) / 0.2, abs(evidence / threshold - 1))
        if prior is not None and margin < 0.12:
            labels.append(prior[i])
        else:
            labels.append(int(through) + 2 * int(stepped))
        margins.append(margin)
    return tuple(labels), min(margins)


def padded(tokens):
    if not 1 <= len(tokens) <= LIMIT:
        raise ValueError("unsupported detected component count")
    return torch.from_numpy(np.pad(tokens, ((0, LIMIT - len(tokens)), (0, 0)))).float()


class CutEncoder(nn.Module):
    """Permutation-equivariant attention over observed regions, one four-way head per token."""

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(WIDTH, 32)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(32, 4, 64, batch_first=True), 2, enable_nested_tensor=False
        )
        self.head = nn.Linear(32, 4)

    def forward(self, features):
        return self.head(
            self.encoder(self.project(features), src_key_padding_mask=features[:, :, 0] == 0)
        )


@torch.inference_mode()
def predict(net, tokens):
    probabilities = net(padded(tokens)[None])[0, : len(tokens)].softmax(-1)
    confidence, labels = probabilities.max(-1)
    return tuple(labels.tolist()), float(confidence.min())


def restore(path, seed, release):
    """Load a trusted local fit with restricted deserialization and release checks."""
    net, state = checkpoint.restore(path, CutEncoder, release=release, seed=seed)
    state.pop("release")
    return net, state
