"""One six-view image transformer with bipartite set supervision.

Each camera gets 64 spatial tokens. A learned center score initializes eight
cut queries. Every query carries its own repeat and can move away from its
initial cell. No connected-component detector or cut classifier is external.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from formacad.data import camera
from formacad.kernel.program import CUTS, FACES, SPEC, STOCK, EDGES, PATTERNS
from formacad.models import checkpoint

VERSION = "six-view-program-v2"
GRID = 8
VIEWS = 6
NCUT = 8
# One cut and its repeat always move together in the assignment.
SLOTS = (
    STOCK,
    ("", "draft"),
    ("", *EDGES),
    ("", *EDGES),
    ("", "yaw"),
    ("move",),
    *(("", *CUTS),) * NCUT,
    *(("", *PATTERNS),) * NCUT,
)
CUT = slice(6, 6 + NCUT)
REPEAT = slice(6 + NCUT, 6 + 2 * NCUT)
OPS = tuple(dict.fromkeys(op for slot in SLOTS for op in slot))
NULL = OPS.index("")
ARGS, COUNT, WIDTH = 8, 16, 240
REQUEST, AVAILABLE, TOKENS = 48, 8, 20
REGRESS = TOKENS
# Camera order +X,+Y,+Z,-X,-Y,-Z. Local coordinates on Y faces use X,Z.
SIDE = np.array([2, 5, 0, 3, 4, 1])
AXES = np.array([[1, 2], [0, 2], [0, 1]] * 2)
XY = np.array(
    [[(x + 0.5 - GRID / 2, y + 0.5 - GRID / 2) for y in range(GRID) for x in range(GRID)]] * 6
)
XY[[1, 4]] = XY[[1, 4], :, ::-1]
assert set(OPS) == {"", *SPEC} and max(map(len, SPEC.values())) <= ARGS


def _input(views, request="", measurements=()):
    spans, center = camera.measure(views)
    if "negative_mask" not in views:
        raise ValueError("six registered views required")
    relative = center - views["center_mm"]
    supplied = np.asarray(measurements, dtype=float)
    if supplied.ndim != 1 or supplied.size > AVAILABLE or not np.isfinite(supplied).all():
        raise ValueError("expected up to eight finite measurements")
    text = request.encode("utf-8")
    if len(text) > REQUEST:
        raise ValueError("request hint exceeds 48 UTF-8 bytes")
    hints = np.zeros(REQUEST, dtype=np.int64)
    hints[: len(text)] = np.frombuffer(text, np.uint8).astype(np.int64) + 1
    depth = np.concatenate([views[p + "depth_mm"] for p in camera.VIEWS]).astype(float)
    mask = np.concatenate([views[p + "mask"] for p in camera.VIEWS])
    depth -= np.tile(relative, 2)[:, None, None]
    depth[3:] *= -1
    pixels = np.where(mask, np.clip(depth / np.tile(spans, 2)[:, None, None], -2, 2), np.nan)
    bank = np.full(TOKENS, np.nan)
    bank[:12] = [0, *spans, *center, float(views["pitch_mm"]), depth.shape[-1], *relative]
    bank[12 : 12 + len(supplied)] = supplied
    cell = bank[7] * bank[8] / GRID
    anchors = (XY - relative[AXES][:, None, :] / cell).reshape(-1, 2)
    return pixels.astype(np.float16), bank, hints, anchors.astype(np.float32)


def measure(views):
    return _input(views)[1]


def _scale(field, bank):
    # A grid unit is resolution/GRID pixels. Convert to mm only via observed pitch.
    return 5.0 if field == "angle" else bank[7] * bank[8] / GRID


def _targets(rows, bank):
    """Operation, face, count, pointer sources, continuous targets in grid units."""
    labels = np.full((len(SLOTS), 3 + 2 * ARGS), -1, np.float32)
    labels[:, 0] = NULL
    cuts = 0
    previous = None
    for op, *args in rows:
        if op in CUTS:
            if cuts >= NCUT:
                raise ValueError("outside decoder operation budget")
            slot = CUT.start + cuts
            cuts += 1
        elif op in PATTERNS:
            if previous not in CUTS:
                raise ValueError("repeat requires cut")
            slot = REPEAT.start + cuts - 1
        elif op in EDGES:
            slot = 2 + FACES.index(args[0])
        else:
            slot = next(i for i, allowed in enumerate(SLOTS) if op in allowed)
        if labels[slot, 0] != NULL or op not in SLOTS[slot]:
            raise ValueError("outside decoder operation budget")
        previous = op
        labels[slot, 0] = OPS.index(op)
        for j, (field, value) in enumerate(zip(SPEC[op], args, strict=True)):
            if field == "face":
                labels[slot, 1] = FACES.index(value)
            elif field == "count":
                if not 2 <= value < COUNT:
                    raise ValueError("count outside vocabulary")
                labels[slot, 2] = value
            else:
                source = REGRESS
                if op == "move":
                    source = {"x": 4, "y": 5, "z": 6}[field]
                elif op in STOCK:
                    source = {"width": 1, "length": 2, "height": 3}.get(field, REGRESS)
                elif value == 0:
                    source = 0
                matches = np.flatnonzero(bank[12:] == value)
                if len(matches) and field != "angle":
                    source = 12 + matches[0]
                labels[slot, 3 + j] = source
                labels[slot, 3 + ARGS + j] = value / _scale(field, bank)
    if NULL in labels[[0, 5], 0]:
        raise ValueError("missing stock or placement")
    return labels


def _conv(source, target, stride):
    return [nn.Conv2d(source, target, 3, stride, 1, bias=False), nn.BatchNorm2d(target), nn.SiLU()]


class Program(nn.Module):
    """Shared CNN, global context encoder and spatial cross-attention decoder."""

    def __init__(self, resolution=None):
        super().__init__()
        if resolution not in (None, 64, 128):
            raise ValueError("expected 64 or 128")
        self.resolution = resolution
        self.image = nn.Sequential(
            nn.PixelUnshuffle(2),
            *_conv(12, 32, 2),
            *_conv(32, 64, 2),
            *_conv(64, 64, 1),
            *_conv(64, 128, 2),
            *_conv(128, 128, 1),
        )
        self.project = nn.Linear(128, WIDTH)
        self.view = nn.Parameter(torch.randn(6, 1, WIDTH) * 0.15)
        self.grid = nn.Parameter(torch.randn(1, GRID**2, WIDTH) * 0.08)
        self.coord = nn.Linear(2, WIDTH)
        self.bytes = nn.Embedding(257, WIDTH, padding_idx=0)
        self.numbers = nn.Linear(2, WIDTH)
        self.source = nn.Parameter(torch.randn(TOKENS + 1, WIDTH) * 0.25)
        self.queries = nn.Parameter(torch.randn(len(SLOTS), WIDTH) * 0.22)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(WIDTH, 4, 672, 0.0, "gelu", batch_first=True),
            1,
            enable_nested_tensor=False,
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(WIDTH, 4, 672, 0.0, "gelu", batch_first=True), 5
        )
        self.center = nn.Sequential(nn.Linear(WIDTH, 96), nn.SiLU(), nn.Linear(96, 1))
        nn.init.constant_(self.center[-1].bias, -2.4)
        self.proposal_score = nn.Linear(1, WIDTH)
        self.residual = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH))
        self.operation = nn.Linear(WIDTH, len(OPS))
        self.category = nn.Linear(WIDTH, len(FACES) + COUNT)
        self.condition = nn.Embedding(len(OPS), WIDTH)
        self.keys = nn.Linear(WIDTH, 32)
        self.pointer = nn.Sequential(
            nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, ARGS * 32)
        )
        self.regression = nn.Sequential(nn.Linear(WIDTH, 384), nn.GELU(), nn.Linear(384, ARGS))
        self.register_buffer(
            "forbidden",
            torch.tensor([[op not in slot for op in OPS] for slot in SLOTS]),
            persistent=False,
        )
        self.register_buffer(
            "sides", torch.tensor(SIDE).repeat_interleave(GRID**2), persistent=False
        )

    def images(self, pixels, values, anchors):
        n, views, height, width = pixels.shape
        if (
            views != VIEWS
            or height != width
            or height not in (64, 128)
            or self.resolution not in (None, height)
        ):
            raise ValueError("unexpected view resolution")
        mask = torch.isfinite(pixels)
        depth = pixels.float().nan_to_num()
        lengths = values[:, 1:4].repeat(1, 2)[:, :, None, None]
        relief = torch.where(mask, ((0.5 - depth) * lengths / 5).clamp(-1, 1), 0.0)
        # Camera is part of the batch, never a convolution channel.
        planes = torch.stack([depth, mask, relief], 2).flatten(0, 1)
        if height == 64:
            planes = F.interpolate(planes, scale_factor=2, mode="nearest")
        encoded = self.image(planes).flatten(2).transpose(1, 2)
        spatial = self.project(encoded).reshape(n, VIEWS, GRID**2, WIDTH) + self.view + self.grid
        return spatial.flatten(1, 2) + self.coord(anchors / GRID)

    def forward(self, pixels, values, hints, anchors):
        size = len(values)
        patches = self.images(pixels, values, anchors)
        valid = torch.isfinite(values)
        numbers = (
            self.numbers(torch.stack([values.nan_to_num() / 50, valid], -1)) + self.source[:-1]
        )
        context = torch.cat(
            [
                patches.reshape(size, VIEWS, -1, WIDTH).mean(2),
                numbers,
                self.bytes(hints).sum(1, keepdim=True) / 4,
            ],
            1,
        )
        context = self.encoder(context)
        scores = self.center(patches + context[:, :VIEWS].repeat_interleave(GRID**2, 1)).squeeze(-1)
        top = scores.topk(NCUT, dim=1).indices
        batch = torch.arange(size, device=values.device)[:, None]
        selected = patches[batch, top] + self.proposal_score(scores[batch, top, None])
        initial = torch.cat([context[:, :6], selected, selected], 1) + self.queries
        hidden = self.decoder(initial, torch.cat([patches, context], 1)) + self.residual(initial)
        op = self.operation(hidden).masked_fill(self.forbidden, -1e4)
        face, count = self.category(hidden).split([len(FACES), COUNT], -1)
        face = face.clone()
        face[:, CUT] += 3 * F.one_hot(self.sides[top], len(FACES))
        # Include an explicit regression choice even if every pointer is legal.
        keys = self.keys(
            torch.cat([context[:, 6 : 6 + TOKENS], self.source[-1:].expand(size, 1, -1)], 1)
        )
        offset = anchors[batch, top]
        return op, face, count, hidden, keys, offset, scores, top

    def numbers_for(self, outputs, values, operations):
        _, _, _, hidden, keys, offset, _, _ = outputs
        conditional = hidden + self.condition(operations)
        query = self.pointer(conditional).reshape(len(values), -1, 32)
        pointers = (query @ keys.transpose(1, 2)).reshape(
            len(values), len(SLOTS), ARGS, -1
        ) / 32**0.5
        mask = F.pad(torch.isfinite(values), (0, 1), value=True)
        # Camera metadata is context only.
        mask[:, 7:12] = False
        regression = self.regression(conditional)
        regression[:, CUT, 1:3] += offset
        return pointers.masked_fill(~mask[:, None, None], -1e4), regression


@torch.no_grad()
def _match(outputs, anchors, labels, sides):
    """Assign cuts and attached repeats jointly. Also supervise dense proposals.

    Hungarian matching on the full grid assigns unique foreground cells even
    when two centers fall into the same cell. Decoder matching uses only the
    eight predicted proposals, with extra cost for wrong operation and face.
    """
    op, face, _, _, _, _, scores, top = outputs
    target = labels[:, CUT]
    distance = torch.cdist(anchors, target[:, :, 3 + ARGS + 1 : 3 + ARGS + 3])
    cost = distance + 4 * (sides[None, :, None] != target[:, None, :, 1])
    reduced = cost.gather(1, top[:, :, None].expand(-1, -1, NCUT))
    reduced -= op[:, CUT].softmax(-1).gather(2, target[:, None, :, 0].long().expand(-1, NCUT, -1))
    reduced -= (
        face[:, CUT]
        .softmax(-1)
        .gather(2, target[:, None, :, 1].long().clamp_min(0).expand(-1, NCUT, -1))
    )
    packed = torch.cat([cost, reduced, target[:, None, :, 0]], 1).cpu().numpy()
    dense = np.zeros(scores.shape, np.float32)
    order = np.tile(np.arange(len(SLOTS)), (len(labels), 1))
    cells = scores.shape[1]
    for i, item in enumerate(packed):
        active = item[-1] != NULL
        if active.any():
            indices, _ = linear_sum_assignment(item[:cells, active])
            dense[i, indices] = 1
            rows, cols = linear_sum_assignment(item[cells:-1, active])
            assignment = np.empty(NCUT, int)
            assignment[rows] = np.flatnonzero(active)[cols]
            remaining = np.ones(NCUT, bool)
            remaining[rows] = False
            assignment[remaining] = np.flatnonzero(~active)
            for group in (CUT, REPEAT):
                order[i, group] = group.start + assignment
    batch = torch.arange(len(labels), device=labels.device)[:, None]
    return labels[batch, torch.as_tensor(order, device=labels.device)], torch.as_tensor(
        dense, device=labels.device
    )


def loss(model, pixels, values, hints, anchors, labels):
    outputs = model(pixels, values, hints, anchors)
    op, face, count, _, _, _, scores, _ = outputs
    matched, dense = _match(outputs, anchors, labels, model.sides)
    operations = matched[:, :, 0].long()
    pointers, regression = model.numbers_for(outputs, values, operations)
    sources = matched[:, :, 3 : 3 + ARGS].long()

    def ce(logits, target, weights=None):
        return F.cross_entropy(
            logits.flatten(0, -2),
            target.long().flatten(),
            weight=weights,
            ignore_index=-1,
            reduction="sum",
        ) / (target >= 0).sum().clamp_min(1)

    focus = (dense - scores.sigmoid()).square()
    centers = (
        focus * F.binary_cross_entropy_with_logits(scores, dense, reduction="none")
    ).sum() / dense.sum().clamp_min(len(labels))
    weights = op.new_ones(len(OPS))
    weights[NULL] = 0.25
    active = sources == REGRESS
    errors = F.smooth_l1_loss(regression, matched[:, :, 3 + ARGS :], reduction="none", beta=0.15)
    numeric = (errors * active).sum() / active.sum().clamp_min(1)
    return (
        ce(op[:, :6], operations[:, :6])
        + 3 * ce(op[:, CUT], operations[:, CUT], weights)
        + 2
        * ce(
            op[:, REPEAT],
            operations[:, REPEAT].masked_fill(operations[:, CUT] == NULL, -1),
            weights,
        )
        + 0.6 * ce(face[:, CUT], matched[:, CUT, 1])
        + 0.4 * ce(count, matched[:, :, 2])
        + ce(pointers, sources)
        + numeric
        + 0.4 * centers
    )


def decode(outputs, bank):
    operation, face, count, pointers, regression = outputs
    result = []
    active = False
    for i in (
        0,
        1,
        2,
        3,
        *(j for k in range(NCUT) for j in (CUT.start + k, REPEAT.start + k)),
        4,
        5,
    ):
        op = OPS[operation[i].argmax()]
        if CUT.start <= i < CUT.stop:
            active = bool(op)
        if (
            not op
            or (i >= REPEAT.start and not active)
            or (op == "draft" and result[0][0] == "revolve")
        ):
            continue
        row = [op]
        for j, field in enumerate(SPEC[op]):
            if field == "face":
                row.append(FACES[i - 2 if op in EDGES else face[i].argmax()])
            elif field == "count":
                minimum = 3 if op in ("polygon", "circular") else 2
                row.append(int(count[i, minimum:].argmax() + minimum))
            else:
                legal = np.isfinite(bank)
                legal[7:12] = False
                signed = field in ("x", "y", "z", "dx", "dy", "angle")
                pilot = field == "depth" and op in ("counterbore", "countersink")
                if not signed:
                    legal &= bank >= 0 if pilot else bank > 0
                source = np.where(np.r_[legal, True], pointers[i, j], -np.inf).argmax()
                value = float(
                    bank[source] if source != REGRESS else regression[i, j] * _scale(field, bank)
                )
                if field == "angle":
                    value = float(np.clip(value, -15, 15)) or 0.001
                elif not signed and not (pilot and source != REGRESS and value == 0):
                    value = max(value, 0.01)
                if field == "upper_diameter":
                    value = min(value, row[1] * 0.99)
                if field == "lower_height":
                    value = min(value, row[2] * 0.99)
                if field == "mouth":
                    value = max(value, row[4] + 0.01)
                if field == "shoulder" and row[5]:
                    value = min(value, row[5] * 0.99)
                if field == "length" and op == "slot":
                    value = min(value, row[4] * 0.99)
                row.append(value)
        result.append(row)
    return result


@torch.inference_mode()
def predict(model, views, request="", measurements=()):
    pixels, bank, hints, anchors = _input(views, request, measurements)
    device = next(model.parameters()).device
    batch = [
        torch.as_tensor(item, device=device, dtype=dtype).unsqueeze(0)
        for item, dtype in zip(
            (pixels, bank, hints, anchors),
            (torch.float32, torch.float32, torch.long, torch.float32),
            strict=True,
        )
    ]
    outputs = model(*batch)
    decoded = (*outputs[:3], *model.numbers_for(outputs, batch[1], outputs[0].argmax(-1)))
    if not all(torch.isfinite(item).all() for item in decoded):
        raise ValueError("nonfinite model prediction")
    return decode([item[0].cpu().numpy() for item in decoded], bank)


def load(path, device="cpu"):
    model, _ = checkpoint.restore(path, Program, version=VERSION, operations=list(OPS))
    return model.to(device)
