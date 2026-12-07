"""Six-view program decoder. Exact scalar values bypass the learned embedding.

Parallel queries describe typed operation slots. Unused optional slots emit a
null operation. This bounded language permits three independent cuts, one edge
modifier and one pattern. Execution and refinement remain explicit caller steps.
"""

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as functional

from formacad.data import camera
from formacad.kernel.program import CUTS, FACES, SPEC
from formacad.models import checkpoint

VERSION = "six-view-program-v1"

SLOTS = (
    ("box", "cylinder", "polygon", "revolve"),
    ("", "draft"),
    ("", "fillet", "chamfer"),
    *(("", *CUTS),) * 3,
    ("", "linear", "circular"),
    ("", "yaw"),
    ("move",),
)
OPS = tuple(dict.fromkeys(op for slot in SLOTS for op in slot))
ARGS = 8
WIDTH = 256
COUNT = 16
TOKENS = 160
REQUEST = 48
AVAILABLE = 8
RULER = np.arange(-22, 66, dtype=float)
assert set(OPS) == {"", *SPEC} and max(map(len, SPEC.values())) <= ARGS


def _regions(depth, valid, back, pitch, offset, span, axis):
    """Generic 2-D component moments and two depth strata, ordered left to right.

    These noisy observations do not assert any operation or recover hidden
    material. Edge returns and skew can contaminate or erase small regions.
    """
    closed = ndimage.binary_closing(valid | back, iterations=2)
    inside = ndimage.binary_fill_holes(closed)
    footprint = ndimage.binary_erosion(inside, iterations=2)
    if axis == 2:
        near = np.percentile(depth[valid], 75)
    else:
        # Estimate local vertical support on a curved side instead of treating
        # the entire exterior curvature as a recess.
        near = np.max(np.where(valid, depth, -np.inf), axis=axis, keepdims=True)
    gap = near - depth
    low = gap > max(1.8, min(3.0, span * 0.065))
    # Require neighboring missing rays. Single dropouts do not mark openings.
    empty = ~valid & ~back
    hole = empty & (ndimage.uniform_filter(empty.astype(float), 3) > 0.3)
    field = footprint & (hole | (valid & low))
    labels, _ = ndimage.label(ndimage.binary_closing(field))
    areas = np.bincount(labels.ravel())[1:]
    regions = []
    border = footprint & ~ndimage.binary_erosion(footprint)
    # Prefer enclosed components over peripheral strips on curved surfaces.
    touched = set(np.unique(labels[border]))
    order = sorted(np.argsort(-areas)[:6], key=lambda i: i + 1 in touched)
    interior_exists = any(i + 1 not in touched and areas[i] >= 5 for i in order)
    for index in order:
        if areas[index] < 4 or len(regions) == 3 or (interior_exists and index + 1 in touched):
            continue
        region = labels == index + 1
        y, x = np.where(region)
        projected = np.array([x, y])
        position = (projected.mean(1) - 31.5) * pitch - offset
        span_xy = (np.ptp(projected, axis=1) + 1) * pitch
        if axis == 1:
            position, span_xy = position[::-1], span_xy[::-1]
        values = gap[region & valid & low]
        quantiles = (
            np.percentile(values, [5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95])
            if len(values)
            else np.zeros(11)
        )
        shallow, deep = quantiles[[2, 8]]
        missing = region & hole
        inner = (gap > (shallow + deep) / 2) & valid if deep - shallow > 2 else valid
        if missing.sum() >= max(4, 0.12 * len(x)):
            inner = missing
            deep = 0.0
        diameter = 2 * pitch / np.sqrt(np.pi)
        outer = diameter * np.sqrt(len(x))
        interior = diameter * np.sqrt((region & inner).sum())
        # Local shape and relief statistics deliberately omit stock identity.
        # A shared learned cut classifier can reuse these across unseen stocks.
        aspect = max(span_xy) / min(span_xy)
        fill = len(x) * pitch**2 / np.prod(span_xy)
        radial = np.hypot(x - x.mean(), y - y.mean()) * pitch / max(outer, 0.1)
        projected_radius = np.percentile(radial, [50, 80, 95])
        profile = quantiles / max(float(quantiles[-1]), 1.0)
        standardized = (projected - projected.mean(1, keepdims=True)) / np.maximum(
            projected.std(1, keepdims=True), 0.5
        )
        features = [
            min(aspect, 5),
            fill,
            missing.sum() / len(x),
            len(values) / len(x),
            interior / outer,
            outer / 20,
            shallow / 12,
            deep / 12,
            *projected_radius,
            *profile,
            np.std(profile),
            np.max(np.diff(profile)),
            *np.mean(standardized**4, axis=1),
            np.mean(np.prod(standardized**2, axis=0)),
            np.mean(np.min(abs(standardized), axis=0) > 1),
        ]
        regions.append(([*position, *span_xy, outer, interior, shallow, deep], features))
    crest = valid & ~low
    loss = valid.sum() / max(inside.sum(), 1)
    high_width = 2 * pitch * np.sqrt(crest.sum() / (np.pi * max(loss, 0.5)))
    lower = span - np.median(gap[valid & low]) if (valid & low).any() else 0.0
    return high_width, lower, regions


def _input(views, request="", measurements=()):
    spans, center = camera.measure(views)
    pitch = float(views["pitch_mm"])
    relative = center - views["center_mm"]
    if "negative_mask" not in views:
        raise ValueError("six registered views required")
    supplied = np.asarray(measurements, dtype=float)
    if supplied.ndim != 1 or supplied.size > AVAILABLE or not np.isfinite(supplied).all():
        raise ValueError("expected up to eight finite measurements")
    text = request.encode("utf-8")
    if len(text) > REQUEST:
        raise ValueError("request hint exceeds 48 UTF-8 bytes")
    hints = np.zeros(REQUEST, dtype=np.int16)
    hints[: len(text)] = np.frombuffer(text, np.uint8).astype(np.int16) + 1
    depth = np.concatenate([views[p + "depth_mm"] for p in camera.VIEWS]).astype(float)
    mask = np.concatenate([views[p + "mask"] for p in camera.VIEWS])
    depth -= np.tile(relative, 2)[:, None, None]
    depth[3:] *= -1
    lengths = np.tile(spans, 2)[:, None, None]
    bank = np.full(TOKENS, np.nan)
    bank[:8] = [0.0, *spans, *center, pitch]
    # Three top components and one from each other view. Numeric observations
    # alone populate these slots, even when no corresponding operation exists.
    local = np.zeros((8, 28), dtype=np.float32)
    cursor = 16
    for axis in (2, 5, 0, 3, 1, 4):
        crest, lower, regions = _regions(
            depth[axis],
            mask[axis],
            mask[(axis + 3) % 6],
            pitch,
            relative[[(axis + 1) % 3, (axis + 2) % 3]],
            spans[axis % 3],
            axis % 3,
        )
        if axis == 2:
            bank[8:10] = crest, lower
        limit = 3 if axis == 2 else 1
        for index, (region, features) in enumerate(sorted(regions[:limit])):
            local[(cursor - 16) // 8 + index] = features
            bank[cursor + 8 * index : cursor + 8 * (index + 1)] = region
        cursor += 8 * limit
    bank[10:16] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    # A signed pitch ruler gives the decoder fallback pointers for unobserved
    # spans. Small angular candidates use the same scalar vocabulary.
    bank[64:-AVAILABLE] = RULER * pitch
    bank[-AVAILABLE:][: len(supplied)] = supplied
    pixels = np.where(mask, np.clip(depth / lengths, -2, 2), np.nan)
    return pixels.astype(np.float16), bank, hints, local


def measure(views):
    """Return the camera pointer bank. NaNs indicate unavailable pointers."""
    return _input(views)[1]


def _targets(rows, bank):
    """Encode a bounded program for teacher supervision. No target enters the input."""
    labels = np.full((len(SLOTS), 3 + ARGS), -1, np.int64)
    occupied = set()
    for i, slot in enumerate(SLOTS):
        if "" in slot:
            labels[i, 0] = OPS.index("")
    for op, *args in rows:
        slot = next(
            (i for i, allowed in enumerate(SLOTS) if op in allowed and i not in occupied), None
        )
        if slot is None:
            raise ValueError("outside decoder operation budget")
        occupied.add(slot)
        labels[slot, 0] = OPS.index(op)
        for j, (field, value) in enumerate(zip(SPEC[op], args, strict=True)):
            if field == "face":
                labels[slot, 1] = FACES.index(value)
            elif field == "count":
                if not 2 <= value < COUNT:
                    raise ValueError("count outside vocabulary")
                labels[slot, 2] = value
            else:
                # Prefer repeatable measurement sources to accidental near-ties.
                # Anchors are supervision only. Inference must select each pointer.
                preferred = {}
                if op == "move":
                    preferred = dict(x=4, y=5, z=6)
                elif slot == 0:
                    preferred = dict(width=1, length=2, height=3, upper_diameter=8, lower_height=9)
                elif op in CUTS:
                    start = (
                        16 + 8 * (slot - 3) if args[0] == "top" else 32 + 8 * FACES.index(args[0])
                    )
                    preferred = dict(
                        x=start,
                        y=start + 1,
                        width=start + 2,
                        length=start + 3,
                        diameter=start + (5 if op in ("counterbore", "countersink") else 4),
                        mouth=start + 4,
                        shoulder=start + 6,
                        depth=start + 7,
                    )
                error = abs(bank - value)
                error[64:-AVAILABLE] += 0.35
                if field in preferred:
                    error[preferred[field]] -= 2.0
                error[-AVAILABLE:] -= np.where(error[-AVAILABLE:] < 1e-7, 3.0, 0.0)
                labels[slot, 3 + j] = 0 if value == 0 else np.nanargmin(error)
    if min(labels[:, 0]) < 0:
        raise ValueError("missing stock or placement")
    return labels


class Program(nn.Module):
    """Shared patch encoder and parallel transformer decoder with a copy head."""

    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(72, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, WIDTH, 3, 2, 1),
            nn.BatchNorm2d(WIDTH),
            nn.GELU(),
        )
        self.bytes = nn.Embedding(257, 32, padding_idx=0)
        self.text = nn.Conv1d(32, WIDTH, 3, padding=1)
        self.numbers = nn.Linear(24, WIDTH)
        self.position = nn.Parameter(torch.randn(16 + TOKENS // 8 + 1 + 8, WIDTH) * 0.1)
        self.queries = nn.Parameter(torch.randn(len(SLOTS), WIDTH) * 0.3)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(WIDTH, 4, 768, 0.0, "gelu", batch_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(WIDTH, 4, 768, 0.0, "gelu", batch_first=True), 4
        )
        self.operation = nn.Linear(WIDTH, len(OPS))
        self.local = nn.Sequential(nn.Linear(28, 128), nn.GELU(), nn.Linear(128, WIDTH), nn.GELU())
        self.cut_type = nn.Linear(WIDTH, len(CUTS))
        self.face_condition = nn.Embedding(len(FACES), WIDTH)
        self.condition = nn.Embedding(len(OPS), WIDTH)
        self.category = nn.Linear(WIDTH, len(FACES) + COUNT)
        self.pointer = nn.Sequential(
            nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, ARGS * 32)
        )
        self.keys = nn.Linear(WIDTH, 8 * 32)
        self.register_buffer(
            "forbidden",
            torch.tensor([[op not in slot for op in OPS] for slot in SLOTS]),
            persistent=False,
        )

    def forward(self, pixels, values, hints, local, teacher=None):
        mask = torch.isfinite(pixels)
        depth = pixels.float().nan_to_num()
        lengths = values[:, 1:4].repeat(1, 2)[:, :, None, None]
        relief = torch.where(mask, ((0.5 - depth) * lengths / 5).clamp(-1, 1), 0.0)
        patches = self.image(torch.cat([depth, mask, relief], 1)).flatten(2).transpose(1, 2)
        valid = torch.isfinite(values)
        scalar = values.nan_to_num()
        features = torch.stack(
            [scalar / 50, torch.sign(scalar) * torch.log1p(abs(scalar)) / 4, valid], -1
        )
        numeric = self.numbers(features.reshape(-1, TOKENS // 8, 24))
        text = self.text(self.bytes(hints).transpose(1, 2)).amax(2, keepdim=True).transpose(1, 2)
        regions = self.local(local)
        memory = self.encoder(torch.cat([patches, numeric, regions, text], 1) + self.position)
        hidden = self.decoder(self.queries.expand(len(values), -1, -1), memory)
        ops = self.operation(hidden).masked_fill(self.forbidden, -1e4)
        face, count = self.category(hidden).split([len(FACES), COUNT], -1)
        side = face.argmax(-1) if teacher is None else teacher[:, :, 1].clamp_min(0)
        # Factor presence, location and local cut type. The shared regional
        # logits never condition on stock. Supervision supplies face only
        # during training. At inference the decoder selects it from the views.
        chosen = side[:, 3:6]
        index = torch.where(chosen == 0, torch.arange(3, device=chosen.device), chosen + 2)
        local_logits = self.cut_type(regions).gather(1, index[..., None].expand(-1, -1, len(CUTS)))
        begin = OPS.index(CUTS[0])
        cut_logits = ops[:, 3:6, begin : begin + len(CUTS)]
        gated = cut_logits.logsumexp(-1, keepdim=True) + local_logits.log_softmax(-1)
        ops = ops.clone()
        ops[:, 3:6, begin : begin + len(CUTS)] = gated
        selected = ops.argmax(-1) if teacher is None else teacher[:, :, 0]
        side = torch.where(
            (torch.arange(len(SLOTS), device=side.device)[None, :] >= 2)
            & (torch.arange(len(SLOTS), device=side.device)[None, :] <= 5),
            side,
            0,
        )
        hidden = hidden + self.condition(selected) + self.face_condition(side)
        keys = self.keys(memory[:, 16 : 16 + TOKENS // 8]).reshape(-1, TOKENS, 32)
        query = self.pointer(hidden).reshape(len(values), -1, 32)
        logits = (
            torch.bmm(query, keys.transpose(1, 2)).reshape(-1, len(SLOTS), ARGS, TOKENS) / 32**0.5
        )
        return ops, face, count, logits.masked_fill(~valid[:, None, None, :], -1e4)


def loss(model, pixels, values, hints, local, labels):
    op, face, count, points = model(pixels, values, hints, local, labels)

    def ce(logits, target):
        return functional.cross_entropy(
            logits.flatten(0, -2), target.flatten(), ignore_index=-1, reduction="sum"
        ) / (target >= 0).sum().clamp_min(1)

    # Rare cut kinds get additional weight. All terms optimize one joint model.
    target = labels[:, 3:6, 0]
    rare = torch.isin(
        target,
        torch.tensor(
            [OPS.index(k) for k in ("point", "pocket", "slot", "countersink")], device=target.device
        ),
    )
    return (
        2 * ce(op, labels[:, :, 0])
        + 0.08 * ce(op[:, 3:6], torch.where(rare, target, -1))
        + 0.3 * ce(face, labels[:, :, 1])
        + 0.12 * ce(count, labels[:, :, 2])
        + ce(points, labels[:, :, 3:])
    )


def decode(outputs, bank):
    operation, face, count, pointers = outputs
    result = []
    positive = bank[np.isfinite(bank) & (bank > 0)]
    if not len(positive):
        raise ValueError("no positive measurements")
    for i, index in enumerate(operation.argmax(-1)):
        op = OPS[index]
        if not op:
            continue
        row = [op]
        for j, field in enumerate(SPEC[op]):
            if field == "face":
                row.append(FACES[face[i].argmax()])
            elif field == "count":
                minimum = 3 if op == "polygon" else 2
                row.append(int(count[i, minimum:].argmax() + minimum))
            else:
                legal = np.isfinite(bank)
                if field not in ("x", "y", "z", "dx", "dy", "angle"):
                    legal &= (
                        bank >= 0
                        if field == "depth" and op in ("counterbore", "countersink")
                        else bank > 0
                    )
                if field == "angle":
                    legal &= (abs(bank) <= 15) & (bank != 0)
                # Leave at least one legal pointer for dependent dimensions.
                if (op == "revolve" and field in ("width", "height")) or (
                    op == "slot" and field == "width"
                ):
                    legal &= bank > positive.min()
                if op in ("counterbore", "countersink"):
                    if field == "diameter":
                        legal &= bank < positive.max()
                    if field == "depth":
                        legal &= (bank == 0) | (bank > positive.min())
                if field == "upper_diameter":
                    legal &= bank < row[1]
                if field == "lower_height":
                    legal &= bank < row[2]
                if field == "mouth":
                    legal &= bank > row[4]
                if field == "shoulder" and row[5]:
                    legal &= bank < row[5]
                if op == "slot" and field == "length":
                    legal &= bank < row[4]
                if not legal.any():
                    raise ValueError("no legal measurement token")
                row.append(float(bank[np.where(legal, pointers[i, j], -np.inf).argmax()]))
        result.append(row)
    return result


@torch.inference_mode()
def predict(model, views, request="", measurements=()):
    pixels, bank, hints, local = _input(views, request, measurements)
    device = next(model.parameters()).device
    batch = [
        torch.as_tensor(item, device=device, dtype=dtype).unsqueeze(0)
        for item, dtype in zip(
            (pixels, bank, hints, local),
            (torch.float32, torch.float32, torch.long, torch.float32),
            strict=True,
        )
    ]
    outputs = model(*batch)
    if not all(torch.isfinite(item).all() for item in outputs):
        raise ValueError("nonfinite model prediction")
    return decode([item[0].cpu().numpy() for item in outputs], bank)


def load(path, device="cpu"):
    model, _ = checkpoint.restore(path, Program, version=VERSION, operations=list(OPS))
    return model.to(device)
