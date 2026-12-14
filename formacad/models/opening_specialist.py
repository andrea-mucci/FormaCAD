"""A matched-window classifier for fitted openings, with no program type as input."""

from collections import Counter, defaultdict
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from formacad.data import camera, readable
from formacad.eval import resolution
from formacad.kernel.axial_program import require
from formacad.models import aligned, checkpoint, program
from formacad.solvers import opening_choice, surface_fit

CLASSES = (
    "through",
    "blind",
    "point",
    "counterbore",
    "countersink",
    "slot",
    "pocket",
    "other",
    "none",
)
VARIANTS = ("V1", "V2")
SCHEMA = "formacad.opening-specialist.v1"


class Window(NamedTuple):
    index: int
    view: int
    x: float
    y: float
    span: float


def _span(row):
    # The existing second-pass window uses the *major* mouth span, even
    # though the audit bins elongated features by their minor width.
    if row[0] in ("slot", "pocket"):
        return max(row[4:6])
    return resolution.minor_span(row)


def locations(code, center, pitch, tilt=None):
    """Project every copy onto the fitted entry plane, in native pixel units."""
    if not code:
        return []
    stock = code[0]
    if stock[0] == "box":
        sizes = stock[1:]
    elif stock[0] == "polygon":
        sizes = [stock[2], stock[2], stock[3]]
    else:
        sizes = [stock[1], stock[1], stock[2]]
    yaw = code[-2][1] if code[-2][0] == "yaw" else 0
    rotation = Rotation.from_euler("z", yaw, degrees=True)
    if tilt is not None:
        rotation = Rotation.from_euler("xyz", tilt, degrees=True) * rotation
    matrix = rotation.as_matrix()
    shift = np.asarray(code[-1][1:]) - center
    windows = []
    for index, block in surface_fit._blocks(code):
        axis, sign = readable.AXIS[block[0][1]]
        for row in readable.copies(block):
            xyz = row[2:4]
            xyz.insert(axis, sign * sizes[axis] / 2)
            point = (matrix @ xyz + shift) / pitch + 63.5
            windows.append(
                Window(
                    index,
                    axis + 3 * int(sign < 0),
                    float(point[(axis + 1) % 3]),
                    float(point[(axis + 2) % 3]),
                    _span(row) / pitch,
                )
            )
    return windows


def _matches(truth, code):
    actual = list(surface_fit._blocks(truth or []))
    predicted = list(surface_fit._blocks(code or []))
    indices = {id(block[0]): index for index, block in predicted}
    matched = resolution._matches([g for _, g in actual], [g for _, g in predicted])
    for i, row in matched.items():
        yield actual[i][0], indices[id(row)]


def jitter(truth, code, obs, tilt=None, *, reference_tilt=None):
    """One joint centre/scale residual per matched operation, including patterns.

    The nearest pair of projected instances avoids counting a change in the
    representative copy of a repeat as a large displacement.
    """
    if not truth or not code:
        return []
    center, pitch = obs["center_mm"], float(obs["pitch_mm"])
    left = locations(truth, center, pitch, reference_tilt)
    right = locations(code, center, pitch, tilt)
    samples = []
    for i, j in _matches(truth, code):
        candidates = [
            (b.x - a.x, b.y - a.y, b.span / a.span)
            for a in left
            if a.index == i
            for b in right
            if b.index == j
        ]
        samples.append(min(candidates, key=lambda row: row[0] ** 2 + row[1] ** 2))
    return samples


def control(pixels, bank, owners, view, xy, span):
    """Reuse the second pass' original three channels and 24² bilinear sampler."""
    images = aligned.channels(pixels, bank)[owners, view]
    loc = aligned.Locations(
        torch.zeros_like(view[:, None]), xy[:, None], span[:, None].clamp_min(0.5), None
    )
    return aligned.tiles(images[:, None], bank[owners, 7], loc)


def native(depth, mask, owners, view, xy, span, pitch):
    """Gather two unwarped 32² ray arrays, with zero validity outside the frame.

    Depth uses an independent observed ring median for each face. Retain the
    fractional centre relative to the window midpoint and span in pixels.
    """
    offset = torch.arange(32, device=depth.device) - 15
    anchor = xy.floor().long()
    x = anchor[:, 0, None, None] + offset[None, None, :]
    y = anchor[:, 1, None, None] + offset[None, :, None]
    inside = (x >= 0) & (x < 128) & (y >= 0) & (y < 128)
    circle = (x - xy[:, 0, None, None]).square() + (y - xy[:, 1, None, None]).square()
    ring = circle > (span[:, None, None] / 2).square()
    channels = []
    for v in (view, (view + 3) % 6):
        indices = owners[:, None, None], v[:, None, None], y.clamp(0, 127), x.clamp(0, 127)
        valid = mask[indices] & inside
        raw = depth[indices] * torch.where(v[:, None, None] < 3, 1, -1)
        support = valid & ring
        support = torch.where(support.any((-2, -1), keepdim=True), support, valid)
        baseline = raw.masked_fill(~support, torch.nan).flatten(1).nanmedian(1).values.nan_to_num()
        delta = (raw - baseline[:, None, None]) / (span * pitch[owners]).clamp_min(0.1)[
            :, None, None
        ]
        channels.extend([delta.masked_fill(~valid, 0), valid])
    return torch.stack(channels, 1), torch.cat([xy - anchor - 0.5, span[:, None]], 1)


class Specialist(nn.Module):
    """The two variants have identical trainable layers and parameter counts."""

    def __init__(self, variant):
        super().__init__()
        require(variant in VARIANTS, "unknown input variant")
        self.variant = variant
        layers = []
        channels = 8
        for width, stride in ((24, 1), (32, 2), (48, 1), (64, 2), (80, 1), (96, 2)):
            layers.extend(
                [
                    nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                ]
            )
            channels = width
        self.classifier = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(3),
            nn.Flatten(),
            nn.Linear(96 * 9, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, len(CLASSES)),
        )

    def forward(self, image, meta=None):
        image = image.float()
        if self.variant == "V1":
            # Zero padding leaves the control with only its original three inputs.
            features = F.pad(image, (0, 0, 0, 0, 0, 5))
        else:
            dx, dy, span = meta.float().unbind(1)
            offset = torch.arange(32, device=image.device) - 15.5
            size = span[:, None, None].clamp_min(0.5)
            x = (offset[None, None, :] - dx[:, None, None]) / size
            y = (offset[None, :, None] - dy[:, None, None]) / size
            radius = (x.square() + y.square()).sqrt()
            coords = torch.stack(torch.broadcast_tensors(x, y, radius, size / 16), 1)
            features = torch.cat([image, coords], 1)
        return self.classifier(features.clamp(-8, 8))


def load(path, device="cpu"):
    record = torch.load(path, map_location="cpu", weights_only=True)
    variant = record.get("variant")
    model, _ = checkpoint.restore_record(
        record, lambda: Specialist(variant), schema=SCHEMA, classes=CLASSES
    )
    return model.to(device)


@torch.inference_mode()
def predict(model, obs, code, tilt=None):
    """Return one posterior per drafted operation. No reference data is accepted."""
    windows = locations(code, obs["center_mm"], float(obs["pitch_mm"]), tilt)
    if not windows:
        return {}
    device = next(model.parameters()).device
    owners = torch.zeros(len(windows), dtype=torch.long, device=device)
    view = torch.tensor([w.view for w in windows], device=device)
    xy = torch.tensor([(w.x, w.y) for w in windows], dtype=torch.float32, device=device)
    span = torch.tensor([w.span for w in windows], dtype=torch.float32, device=device)
    if model.variant == "V1":
        pixels, bank, *_ = program._input(obs)
        images = control(
            torch.as_tensor(pixels, device=device)[None],
            torch.as_tensor(bank, device=device, dtype=torch.float32)[None],
            owners,
            view,
            xy,
            span,
        )
        logits = model(images)
    else:

        def array(key, dtype):
            views = np.concatenate([obs[p + key] for p in camera.VIEWS])
            return torch.as_tensor(views, dtype=dtype, device=device)[None]

        pitch = torch.tensor([float(obs["pitch_mm"])], device=device)
        images, meta = native(
            array("depth_mm", torch.float32),
            array("mask", torch.bool),
            owners,
            view,
            xy,
            span,
            pitch,
        )
        logits = model(images, meta)
    groups = defaultdict(list)
    for window, values in zip(windows, logits.softmax(-1).cpu().numpy(), strict=True):
        groups[window.index].append(values)
    return {
        i: dict(zip(CLASSES, np.mean(rows, axis=0).tolist(), strict=True))
        for i, rows in groups.items()
    }


def probe(truth, code, probabilities, pitch):
    """Score only location-matched operations, irrespective of predicted kind."""
    out = []
    for i, j in _matches(truth, code):
        expected = truth[i][0]
        scores = probabilities[j] if j in probabilities else probabilities[str(j)]
        winner = max(CLASSES, key=scores.__getitem__)
        out.append(
            dict(
                size=resolution.opening_bin(resolution.minor_span(truth[i]) / pitch),
                family=opening_choice.family(expected),
                truth=expected,
                network=code[j][0],
                specialist=winner,
            )
        )
    return out


def summarize(records):
    """Tabulate paired accuracies and truth-row confusion matrices, in CLASSES order."""
    bins = defaultdict(Counter)
    tables = {
        name: np.zeros((len(CLASSES), len(CLASSES)), int) for name in ("network", "specialist")
    }
    for row in records:
        actual = CLASSES.index(row["truth"])
        counts = dict(n=1)
        for name, matrix in tables.items():
            predicted = CLASSES.index(row[name])
            matrix[actual, predicted] += 1
            counts[name] = int(actual == predicted)
        for size in (row["size"], "all"):
            for family in (row["family"], "all"):
                bins[family + "/" + size].update(counts)
        if row["size"] in ("4-6", "6-8"):
            for family in (row["family"], "all"):
                bins[family + "/4-8"].update(counts)
    overall, step = bins["all/4-8"], bins["step/4-8"]
    passed = bool(
        overall["n"]
        and step["n"]
        and 100 * overall["specialist"] >= 82 * overall["n"]
        and 100 * step["specialist"] >= 70 * step["n"]
    )
    return dict(
        bins=dict(bins),
        classes=CLASSES,
        passed=passed,
        confusion={name: table.tolist() for name, table in tables.items()},
    )
