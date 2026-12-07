"""Diagnostic height readouts with matched initialization and update order."""

import numpy as np
import torch
from torch import nn

from formacad.data import camera

SEEDS = (53041, 53042)
MODES = ("pooled", "native")


def samples(depth, mask, mode):
    """Match valid pixel counts exactly when replacing a tile by its masked mean."""
    if mode == "native":
        return depth[mask]
    if mode != "pooled":
        raise ValueError("unknown resolution")
    counts = mask.reshape(8, 8, 8, 8).sum((1, 3))
    sums = np.where(mask, depth, 0).reshape(8, 8, 8, 8).sum((1, 3))
    return np.repeat((sums / np.maximum(counts, 1)).ravel(), counts.ravel())


def features(obs, mode):
    values = []
    for prefix, sign in zip(camera.VIEWS, (1, -1)):
        depth = obs[prefix + "depth_mm"][2]
        mask = obs[prefix + "mask"][2]
        hits = samples(depth, mask, mode)
        values.extend(np.quantile(sign * hits, [0.25, 0.5, 0.75, 0.9, 0.98]))
    return np.asarray(values, np.float32) / 50


def fit(inputs, heights, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(10, 16), nn.SiLU(), nn.Linear(16, 1))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
        x = torch.as_tensor(np.asarray(inputs), dtype=torch.float32)
        y = torch.as_tensor(heights, dtype=torch.float32) / 100
        for _ in range(120):
            for batch in torch.randperm(len(y)).split(64):
                optimizer.zero_grad()
                error = model(x[batch]).flatten() - y[batch]
                loss = error.abs().mean()
                loss.backward()
                optimizer.step()
        return model.eval()


@torch.inference_mode()
def predict(model, obs, mode):
    return float(model(torch.from_numpy(features(obs, mode))).item() * 100)
