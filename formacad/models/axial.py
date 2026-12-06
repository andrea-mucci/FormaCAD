"""Small observation-to-program experiment. Metric pose and spans bypass the network."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from formacad.solvers.axial_fit import envelope

SCHEMA = "formacad.axial.encoder.v1"
BINS = 32


def features(obs):
    """Translation-invariant points and top-view annuli at native pixel resolution."""
    center, spans = map(np.asarray, envelope(obs))
    if (
        center.shape != (3,)
        or spans.shape != (3,)
        or not np.isfinite([center, spans]).all()
        or min(spans) <= 0
    ):
        raise ValueError("invalid measured envelope")
    points = (np.asarray(obs["points_mm"]) - center) / spans
    normals = np.asarray(obs["normals"])
    mask = np.asarray(obs["mask"][2], bool)
    depth = np.asarray(obs["depth_mm"][2])
    camera = np.asarray(obs["center_mm"])
    pitch = float(obs["pitch_mm"])
    if (
        points.shape != (512, 3)
        or normals.shape != points.shape
        or mask.shape != (64, 64)
        or depth.shape != mask.shape
        or not mask.any()
        or not np.isfinite(pitch)
        or pitch <= 0
    ):
        raise ValueError("invalid observation")
    # Empty rays inside a potential opening matter. Preserve their counts independently of depth.
    row, col = np.indices(mask.shape)
    x = (col - 31.5) * pitch + camera[0] - center[0]
    y = (row - 31.5) * pitch + camera[1] - center[1]
    radius = 2 * np.hypot(x, y) / min(spans[:2])
    bins = np.minimum((radius * BINS).astype(int), BINS)

    def histogram(weights):
        return np.bincount(bins.ravel(), weights=weights.ravel(), minlength=BINS + 1)[:BINS]

    total = histogram(np.ones_like(radius))
    hits = histogram(mask)
    below = np.where(mask, (center[2] + spans[2] / 2 - camera[2] - depth) / spans[2], 0)
    profile = np.stack(
        [hits / np.maximum(total, 1), histogram(below) / np.maximum(hits, 1), np.log1p(total) / 6],
        axis=1,
    )
    cloud = np.column_stack([points, normals, np.linalg.norm(points[:, :2], axis=1)])
    aspect = np.log(spans / spans.max())
    if not all(np.isfinite(x).all() for x in (cloud, profile, aspect)):
        raise ValueError("nonfinite observation")
    return tuple(torch.as_tensor(x, dtype=torch.float32) for x in (cloud, profile, aspect))


def target(program):
    return torch.tensor(
        [
            program["solid"] == "cylinder",
            program["through"],
            program["diameter"] / min(program["width"], program["length"]),
            program["depth"] / program["height"],
        ],
        dtype=torch.float32,
    )


class AxialEncoder(nn.Module):
    """Point-set summaries attend to ordered local depth evidence and relative aspect."""

    def __init__(self):
        super().__init__()
        width = 48
        self.points = nn.Sequential(nn.Linear(7, width), nn.GELU(), nn.Linear(width, width))
        self.rays = nn.Linear(3, width)
        self.aspect = nn.Linear(3, width)
        self.position = nn.Parameter(torch.randn(1, BINS + 3, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 4, 96, dropout=0.05, batch_first=True, norm_first=True, activation="gelu"
        )
        self.attention = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4))

    def forward(self, cloud, profile, aspect):
        points = self.points(cloud)
        tokens = torch.cat(
            [
                self.aspect(aspect)[:, None],
                points.amax(1, keepdim=True),
                points.mean(1, keepdim=True),
                self.rays(profile),
            ],
            1,
        )
        return self.output(self.attention(tokens + self.position)[:, 0])


def loss(logits, truth):
    categorical = functional.binary_cross_entropy_with_logits(logits[:, :2], truth[:, :2])
    error = functional.smooth_l1_loss(
        logits[:, 2:].sigmoid(), truth[:, 2:], reduction="none", beta=0.04
    )
    # Through depth follows the measured height by construction.
    return categorical + 4 * (error[:, 0] + (1 - truth[:, 1]) * error[:, 1]).mean()


def decode(obs, logits):
    center, spans = envelope(obs)
    width, length, height = map(float, spans)
    if logits.shape != (4,) or not torch.isfinite(logits).all():
        raise ValueError("invalid prediction")
    cylinder, through, ratio, fraction = logits.detach().sigmoid().tolist()
    solid = "cylinder" if cylinder >= 0.5 else "box"
    if solid == "cylinder":
        width = length = (width + length) / 2
    through = through >= 0.5
    return dict(
        solid=solid,
        through=through,
        width=width,
        length=length,
        height=height,
        diameter=min(width, length) * float(np.clip(ratio, 0.02, 0.95)),
        depth=height if through else height * float(np.clip(fraction, 0.02, 0.95)),
        center=list(map(float, center)),
    )


@torch.inference_mode()
def predict(net, obs):
    inputs = [v.unsqueeze(0) for v in features(obs)]
    return decode(obs, net(*inputs)[0])


def load(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("schema") != SCHEMA or data.get("private") is not True:
        raise ValueError("unrecognized checkpoint")
    net = AxialEncoder()
    net.load_state_dict(data["weights"])
    if not all(torch.isfinite(v).all() for v in net.parameters()):
        raise ValueError("nonfinite weights")
    return net.eval()
