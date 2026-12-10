"""One six-view image transformer with bipartite set supervision.

Each camera gets 64 spatial tokens. A learned center score initializes eight
cut queries. Every query carries its own repeat and can move away from its
initial cell. No connected-component detector or cut classifier is external.
"""

from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from formacad.data import camera
from formacad.kernel.program import CUTS, FACES, SPEC, STOCK, EDGES, PATTERNS
from formacad.models import checkpoint

VERSION = "six-view-program-v2"
ONLINE_VERSION = "six-view-program-online-v1"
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

    def __init__(self, resolution=None, *, arm=None, passes=None):
        super().__init__()
        self.online = arm is not None
        if arm is None:
            arm = "A"
        if arm not in ("A", "B", "C") or (
            passes is not None and (arm != "C" or passes not in (6, 12))
        ):
            raise ValueError("invalid arm or recurrence")
        self.arm = arm
        self.passes = (passes or 6) if arm == "C" else 1
        if resolution not in (None, 64, 128):
            raise ValueError("expected 64 or 128")
        self.resolution = resolution
        self.image = nn.Sequential(
            nn.PixelUnshuffle(2),
            *_conv(28 if arm == "B" else 12, 32, 2),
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
        # Keep C above five million trainable weights without altering the encoder
        # or query width. Its one wider feedforward block is shared at every pass.
        feedforward = 7168 if arm == "C" else 672
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(WIDTH, 4, feedforward, 0.0, "gelu", batch_first=True),
            1 if arm == "C" else 5,
        )
        if arm == "B":
            self.stop = nn.Linear(WIDTH, 1)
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
        if self.arm == "B":
            pixels, draft = pixels.split(VIEWS, dim=1)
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
        channels = [depth, mask, relief]
        if self.arm == "B":
            built = torch.isfinite(draft)
            rendered = draft.float().nan_to_num()
            channels.extend([rendered, built, depth - rendered, mask.float() - built.float()])
        planes = torch.stack(channels, 2).flatten(0, 1)
        if height == 64:
            planes = F.interpolate(planes, scale_factor=2, mode="nearest")
        encoded = self.image(planes).flatten(2).transpose(1, 2)
        spatial = (
            self.project(encoded).reshape(n, VIEWS, self.grid.shape[1], WIDTH)
            + self.view
            + self.grid
        )
        return spatial.flatten(1, 2) + self.coord(anchors / GRID)

    def refine(self, hidden, pixels, values, top):
        return hidden

    def forward(self, pixels, values, hints, anchors):
        return self.stages(pixels, values, hints, anchors)[-1]

    def stages(self, pixels, values, hints, anchors, *, supervise=False):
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
        scores = self.center(
            patches + context[:, :VIEWS].repeat_interleave(self.grid.shape[1], 1)
        ).squeeze(-1)
        top = scores.topk(NCUT, dim=1).indices
        batch = torch.arange(size, device=values.device)[:, None]
        selected = patches[batch, top] + self.proposal_score(scores[batch, top, None])
        initial = torch.cat([context[:, :6], selected, selected], 1) + self.queries
        memory = torch.cat([patches, context], 1)
        residual = self.residual(initial)
        # Include an explicit regression choice even if every pointer is legal.
        keys = self.keys(
            torch.cat([context[:, 6 : 6 + TOKENS], self.source[-1:].expand(size, 1, -1)], 1)
        )
        offset = anchors[batch, top]
        state = 0
        stages = []
        for iteration in range(self.passes):
            state = self.decoder(initial + state, memory)
            if supervise or iteration == self.passes - 1:
                hidden = self.refine(state + residual, pixels, values, top)
                op = self.operation(hidden).masked_fill(self.forbidden, -1e4)
                face, count = self.category(hidden).split([len(FACES), COUNT], -1)
                face = face.clone()
                face[:, CUT] += 3 * F.one_hot(self.sides[top], len(FACES))
                stages.append((op, face, count, hidden, keys, offset, scores, top))
        return stages

    def action_logits(self, outputs):
        """One categorical decision over (proposal, cut kind) pairs and STOP."""
        op, _, _, hidden, *_ = outputs
        choices = op[:, CUT, :][:, :, [OPS.index(name) for name in CUTS]]
        return torch.cat([choices.flatten(1), self.stop(hidden[:, CUT].mean(1))], 1)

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
    if hasattr(model, "training_loss"):
        return model.training_loss(pixels, values, hints, anchors, labels)
    stages = model.stages(pixels, values, hints, anchors, supervise=True)
    return torch.stack(
        [_stage_loss(model, outputs, pixels, values, anchors, labels) for outputs in stages]
    ).mean()


def _stage_loss(model, outputs, pixels, values, anchors, labels, *, assignment=None):
    op, face, count, _, _, _, scores, _ = outputs
    matched, dense = (
        assignment if assignment is not None else _match(outputs, anchors, labels, model.sides)
    )
    operations = matched[:, :, 0].long()
    pointers, regression = model.numbers_for(outputs, values, operations)
    if model.arm == "B":
        # Blank render means stock prediction. Later steps only supervise the
        # next missing operation (including its optional repeat), or STOP.
        initial = ~torch.isfinite(pixels[:, VIEWS:]).flatten(1).any(1)
        matched = matched.clone()
        matched[:, :6, 1:] = matched[:, :6, 1:].masked_fill(~initial[:, None, None], -1)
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
    if model.arm == "B":
        stock = ce(op[:, :6], operations[:, :6].masked_fill(~initial[:, None], -1))
        kinds = torch.tensor([OPS.index(name) for name in CUTS], device=values.device)
        gold = (operations[:, CUT, None] == kinds).flatten(1)
        stop = ~gold.any(dim=1, keepdim=True)
        actions = torch.cat([gold, stop], 1).long().argmax(1)
        cuts = ce(model.action_logits(outputs), actions.masked_fill(initial, -1))
    else:
        stock = ce(op[:, :6], operations[:, :6])
        cuts = ce(op[:, CUT], operations[:, CUT], weights)
    return (
        stock
        + 3 * cuts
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


def decode(outputs, bank, *, yaw_limit=15):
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
                    limit = yaw_limit if op == "yaw" else 15
                    value = float(np.clip(value, -limit, limit)) or 0.001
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
    if model.arm == "B":
        return _feedback(model, views, batch, bank)
    outputs = model(*batch)
    decoded = (*outputs[:3], *model.numbers_for(outputs, batch[1], outputs[0].argmax(-1)))
    if not all(torch.isfinite(item).all() for item in decoded):
        raise ValueError("nonfinite model prediction")
    rows = decode([item[0].cpu().numpy() for item in decoded], bank)
    if model.online:
        # Match the training grammar. Turned stock has no yaw production.
        if rows[0][0] in ("cylinder", "revolve") and rows[-2][0] == "yaw":
            rows.pop(-2)
        for row in rows:
            if row[0] == "through":
                row[1] = {"bottom": "top", "left": "right", "back": "front"}.get(row[1], row[1])
    return rows


def feedback_pixels(render, bank):
    """Express draft rays in the same measured frame as the observed image."""
    depth = np.concatenate([render[p + "depth_mm"] for p in camera.VIEWS]).astype(float)
    mask = np.concatenate([render[p + "mask"] for p in camera.VIEWS])
    depth -= np.tile(bank[9:12], 2)[:, None, None]
    depth[3:] *= -1
    depth /= np.tile(bank[1:4], 2)[:, None, None]
    return np.where(mask, np.clip(depth, -2, 2), np.nan).astype(np.float16)


def _candidate(model, outputs, values, bank, operations, side=None, copies=None):
    """Regenerate number distributions conditional on this discrete alternative."""
    forced = torch.as_tensor(operations, device=values.device).reshape(1, -1)
    numbers = model.numbers_for(outputs, values, forced)
    tensors = (outputs[1], outputs[2], *numbers)
    if not all(torch.isfinite(item).all() for item in tensors):
        raise ValueError("nonfinite model prediction")
    face, count, ptr, reg = [item[0].cpu().numpy().copy() for item in tensors]
    if copies is not None:
        slot, choice = copies
        count[slot] = np.eye(COUNT)[choice]
    if side is not None:
        slot, choice = side
        face[slot] = np.eye(len(FACES))[choice]
    return decode(
        (np.eye(len(OPS))[operations], face, count, ptr, reg),
        bank,
        yaw_limit=getattr(model, "yaw_limit", 15),
    )


def _options(logits, allowed):
    """Conditional log probabilities after masking unavailable grammar branches."""
    keys = list(allowed)
    scores = logits[keys]
    return zip(keys, scores - np.logaddexp.reduce(scores), strict=True)


def _counts(logits, op):
    if op not in (*PATTERNS, "polygon"):
        return [(0, 0.0)]
    return _options(logits, range(2 if op == "linear" else 3, COUNT))


def _ranked(model, outputs, values, bank, current):
    """Rank complete discrete actions by joint log probability, retaining STOP.

    The numeric pointer mode and continuous estimate are decoded afresh for
    each operation. A failed solid may retry another count, repeat, face,
    proposal or operation. The evaluator's process deadline bounds retries.
    """
    op, face, count = [item[0].cpu().numpy() for item in outputs[:3]]
    if not all(np.isfinite(item).all() for item in (op, face, count)):
        raise ValueError("nonfinite model prediction")
    if current is None:
        ranked = []
        for stock, base in _options(op[0], [OPS.index(name) for name in STOCK]):
            kind = OPS[stock]
            choices = [_options(op[i], [OPS.index(name) for name in SLOTS[i]]) for i in range(1, 5)]
            if kind == "revolve":
                choices[0] = [(NULL, 0.0)]
            if kind in ("cylinder", "revolve") and not getattr(model, "turned_yaw", False):
                choices[3] = [(NULL, 0.0)]
            for options in product(*choices, _counts(count[0], kind)):
                head, scores = zip(*options, strict=True)
                ranked.append((base + sum(scores), stock, *head))
        for _, stock, draft, top, bottom, yaw, n in sorted(ranked, reverse=True):
            ids = np.full(len(SLOTS), NULL, dtype=int)
            ids[:6] = [stock, draft, top, bottom, yaw, OPS.index("move")]
            yield _candidate(model, outputs, values, bank, ids, copies=(0, n) if n else None)
        return
    logits = model.action_logits(outputs)[0].cpu().numpy()
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite action")
    # All scores share the same omitted log normalizer over slot-kind pairs and STOP.
    ranked = [(float(logits[-1]), -1, 0, 0, 0, 0)]
    repeats = [OPS.index(name) for name in ("", *PATTERNS)]
    for i, kind in product(range(NCUT), range(len(CUTS))):
        allowed = (0, 2, 4) if CUTS[kind] == "through" else range(len(FACES))
        sides = list(_options(face[CUT.start + i], allowed))
        base = logits[i * len(CUTS) + kind]
        slot = REPEAT.start + i
        for pattern, repeat_score in _options(op[slot], repeats):
            for n, count_score in _counts(count[slot], OPS[pattern]):
                for side, face_score in sides:
                    score = base + face_score + repeat_score + count_score
                    ranked.append((float(score), i, kind, side, pattern, n))
    for _, i, kind, side, pattern, n in sorted(ranked, reverse=True):
        if i < 0:
            yield None
            return
        ids = np.full(len(SLOTS), NULL, dtype=int)
        # decode() requires stock and placement. Keep the existing draft intact.
        ids[0], ids[5] = OPS.index("box"), OPS.index("move")
        ids[CUT.start + i], ids[REPEAT.start + i] = OPS.index(CUTS[kind]), pattern
        action = _candidate(
            model,
            outputs,
            values,
            bank,
            ids,
            (CUT.start + i, side),
            (REPEAT.start + i, n) if n else None,
        )[1:-1]
        split = -2 if current[-2][0] == "yaw" else -1
        yield [*current[:split], *action, *current[split:]]


def _feedback(model, views, batch, bank):
    """Run inside the evaluator's externally supervised native worker."""
    from formacad.kernel import program as kernel

    pixels, values, hints, anchors = batch
    draft = torch.full_like(pixels, torch.nan)
    current = None
    for _ in range(10):
        outputs = model(torch.cat([pixels, draft], 1), values, hints, anchors)
        for candidate in _ranked(model, outputs, values, bank, current):
            if candidate is None:
                return current
            try:
                rendered = camera.render(kernel.triangles(candidate), views)
            except Exception:
                continue
            if not rendered["mask"].any():
                continue
            draft = torch.as_tensor(
                feedback_pixels(rendered, bank), device=pixels.device, dtype=pixels.dtype
            )[None]
            current = candidate
            break
        else:
            raise ValueError("no executable action")
    # The last built program is the bounded decoder output at the iteration cap.
    return current


def load(path, device="cpu", passes=None):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(record, dict) and record.get("version") == ONLINE_VERSION:
        arm = record.get("arm")
        if arm not in ("A", "B", "C"):
            raise ValueError("unknown decoder arm")
        model, _ = checkpoint.restore_record(
            record,
            lambda: Program(128, arm=arm, passes=passes),
            version=ONLINE_VERSION,
            arm=arm,
            operations=list(OPS),
        )
    else:
        if passes is not None:
            raise ValueError("recurrence requires a shared layer")
        model, _ = checkpoint.restore_record(record, Program, version=VERSION, operations=list(OPS))
    return model.to(device)
