"""Learn a positive mixture of paired depth quantiles. No sketch or source features."""

import numpy as np
import torch
from torch import nn


def readings(obs):
    front = np.asarray(obs["depth_mm"])[2]
    rear = np.asarray(obs["negative_depth_mm"])[2]
    top = np.asarray(obs["mask"])[2]
    bottom = np.asarray(obs["negative_mask"])[2]
    if any(x.shape != (64, 64) for x in (front, rear, top, bottom)) or any(
        x.dtype != bool for x in (top, bottom)
    ):
        raise ValueError("invalid opposed images")
    common = top & bottom
    values = front[common].astype(float) - rear[common]
    if len(values) < 16 or not np.isfinite(values).all() or np.median(values) <= 0:
        raise ValueError("insufficient opposed support")
    box = np.percentile(front[top], 99) - np.percentile(rear[bottom], 1)
    if not np.isfinite(box) or box <= 0:
        raise ValueError("invalid envelope")
    return values, float(box)


def descriptor(values):
    return np.percentile(values, [5, 15, 25, 40, 50, 60, 75, 85, 95])


def refine(values, start):
    """Fixed Huber location iterations, with a 0.20 mm transition."""
    for _ in range(12):
        start = np.average(values, weights=1 / np.maximum(0.20, abs(values - start)))
    return float(start)


class QuantileMix(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Sequential(nn.Linear(9, 12), nn.Tanh(), nn.Linear(12, 9))

    def forward(self, x):
        logits = self.weights(torch.asinh(x - x[..., 4:5]))
        return (logits.softmax(-1) * x).sum(-1)


def fit(features, targets, groups, seed):
    if not len(groups) or len(features) != len(groups) or len(targets) != len(groups):
        raise ValueError("missing examples")
    torch.manual_seed(seed)
    net = QuantileMix().double()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    x, y = (torch.as_tensor(np.asarray(a), dtype=torch.double) for a in (features, targets))
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = torch.tensor(1 / counts[inverse] / len(counts))
    for _ in range(120):
        loss = ((net(x) - y).abs() * weights).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net.eval()
