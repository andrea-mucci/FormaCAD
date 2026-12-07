"""Request one axial retake for review. No permission to edit or claim precision."""

import numpy as np
import torch
from torch import nn

from formacad.models import cut_recognition

SEED = 4801
ACTIONS = ("review", "repeat_positive_z", "repeat_negative_z")
WIDTH = 29


def evidence(obs):
    """Select the more incomplete image. Estimate need from initial camera data alone."""
    tokens, xy = cut_recognition.located_regions(obs)
    front, rear = obs["mask"][2], obs["negative_mask"][2]
    pixels = (xy - obs["center_mm"][:2]) / obs["pitch_mm"] + 31.5
    measures = []
    for mask, other in ((front, rear), (rear, front)):
        best = (0.0, 0.0, 0.0)
        for axis in (0, 1):
            # Count empty scanlines supported by many returns on the opposite side.
            support = other.sum(axis=axis)
            missing = (mask.sum(axis=axis) == 0) & (support >= 12)
            if missing.any():
                near = 0.0
                if len(tokens):
                    distances = np.abs(pixels[:, axis, None] - np.flatnonzero(missing)).min(1)
                    radii = tokens[:, 0] * 10 / float(obs["pitch_mm"])
                    near = float(np.exp(-np.maximum(distances - radii, 0) / 3).max())
                best = max(
                    best, (float(support[missing].sum()) / 512, float(missing.sum()) / 16, near)
                )
        measures.append(best)
    choice = 1 + int(measures[1][0] > measures[0][0])
    severity = measures[choice - 1][0]
    if len(tokens):
        bounds = np.concatenate((tokens.min(0), tokens.max(0)))
        margin = cut_recognition.solve(tokens)[1]
    else:
        bounds = np.zeros(2 * cut_recognition.WIDTH)
        margin = 0.0
    features = np.asarray(
        [*measures[0], *measures[1], len(tokens) / 3, margin, float(obs["pitch_mm"]) / 2, *bounds],
        dtype=np.float32,
    )
    return choice, severity, features


def model():
    return nn.Sequential(nn.Linear(WIDTH, 16), nn.Tanh(), nn.Linear(16, 1))


def fit(train, validation):
    """Predict change in exact depth-rule success. Select epoch by validation MSE."""
    torch.manual_seed(SEED)
    net = model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    x, y = (torch.as_tensor(value, dtype=torch.float32) for value in train)
    vx, vy = (torch.as_tensor(value, dtype=torch.float32) for value in validation)
    best = None
    for epoch in range(300):
        optimizer.zero_grad(set_to_none=True)
        (net(x).flatten() - y).square().mean().backward()
        optimizer.step()
        with torch.inference_mode():
            prediction = net(vx).flatten()
            loss = float((prediction - vy).square().mean())
            if best is None or loss < best["validation_mse"]:
                # Aim to request at most half of validation images. Test rate can differ.
                threshold = max(0.0, float(prediction.sort(descending=True).values[len(vy) // 2]))
                best = dict(
                    epoch=epoch + 1,
                    validation_mse=loss,
                    threshold=threshold,
                    parameters=sum(p.numel() for p in net.parameters()),
                    weights={k: v.clone() for k, v in net.state_dict().items()},
                )
    return best


def restore(path, release):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.pop("release") != release:
        raise ValueError("wrong release")
    net = model()
    net.load_state_dict(state.pop("weights"))
    if not np.isfinite(state["threshold"]):
        raise ValueError("invalid threshold")
    return net.eval(), state


@torch.inference_mode()
def decide(signal, net, threshold):
    choice, _, features = signal
    gain = float(net(torch.from_numpy(features)).item())
    if not np.isfinite(gain):
        raise ValueError("nonfinite prediction")
    return choice if gain > threshold else 0


def upper_first(signals, budget):
    """Allocate a fixed batch budget. Positive upper gaps first, then severity, then input order."""
    if type(budget) is not int or not 0 <= budget <= len(signals):
        raise ValueError("invalid repeat budget")
    ranked = sorted(
        range(len(signals)),
        key=lambda i: (signals[i][0] != 1 or signals[i][1] <= 0, -signals[i][1]),
    )
    selected = set(ranked[:budget])
    return [signal[0] if i in selected else 0 for i, signal in enumerate(signals)]
