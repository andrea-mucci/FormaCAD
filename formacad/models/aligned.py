"""Family-first decoder with weight-tied full-resolution local refinement.

Coordinates are expressed in native pixel-centre units (0..127). Teacher crops
and denoising queries exist only inside training_loss. Nothing derived from
labels enters the global decoder or a neighbour's crop.
"""

from functools import cache
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from formacad.models import program

ARMS = ("P2", "P3", "P2+DN", "P4")
FINE_ARM = "T1"
CUT = program.CUT
WIDTH = program.WIDTH
NULL = program.NULL
BLIND, POINT, BORE, SINK, POCKET, SLOT = map(
    program.OPS.index, ("blind", "point", "counterbore", "countersink", "pocket", "slot")
)
PAIRS = ((BLIND, POINT), (BORE, SINK))


@cache
def _constant(device, values):
    """Avoid repeatedly synchronizing transfers of small camera constants."""
    with torch.inference_mode(False):
        return torch.tensor(values, device=device)


class Locations(NamedTuple):
    view: torch.Tensor
    xy: torch.Tensor
    diameter: torch.Tensor
    rim: torch.Tensor


def hierarchical(logits):
    """Choose the family by marginal probability, then its conditional mode."""
    scores = logits.clone()
    for first, second in PAIRS:
        pair = torch.stack([logits[..., first], logits[..., second]], -1)
        joint = pair.logsumexp(-1)
        choose = pair[..., 0] >= pair[..., 1]
        scores[..., first] = joint.masked_fill(~choose, -torch.inf)
        scores[..., second] = joint.masked_fill(choose, -torch.inf)
    return scores


def locations(ops, faces, numbers, values):
    """Project the cut entry centre through placement and yaw into its camera.

    Numerical targets use 16-pixel grid units. Lateral entry planes use half
    the observed span as a stock-support estimate. The Y raster has Z columns.
    """
    cuts = numbers[:, CUT] * 16
    kind = ops[:, CUT]
    view = _constant(faces.device, tuple(program.SIDE.argsort().tolist()))[
        faces[:, CUT].clamp_min(0)
    ]
    axis = view % 3
    d = cuts[..., 3].clamp_min(0.5)
    d = torch.where((kind == BORE) | (kind == SINK), torch.maximum(d, cuts[..., 5]), d)
    d = torch.where((kind == POCKET) | (kind == SLOT), torch.maximum(d, cuts[..., 4]), d)
    spans = values[:, 1:4] / values[:, 7:8]
    entry = spans.gather(1, axis) * torch.where(view < 3, 0.5, -0.5)
    u, v = cuts[..., 1], cuts[..., 2]
    x = torch.where(axis == 0, entry, u)
    y = torch.where(axis == 1, entry, torch.where(axis == 0, u, v))
    z = torch.where(axis == 2, entry, v)
    angle = (numbers[:, 4, :1] * 5).clamp(-17, 17).deg2rad()
    angle = angle.masked_fill(ops[:, 4:5] == NULL, 0)
    c, s = angle.cos(), angle.sin()
    center = (values[:, 4:7] - values[:, 9:12]) / values[:, 7:8]
    translation = numbers[:, 5, :3] * 16 - center + 63.5
    xyz = (x * c - y * s, x * s + y * c, z)
    raster = torch.stack([coord + translation[:, i : i + 1] for i, coord in enumerate(xyz)], -1)
    indices = torch.stack([(axis + 1) % 3, (axis + 2) % 3], -1)
    return Locations(view, raster.gather(2, indices), d, (16 * numbers[:, 2:4, 1]).clamp_min(0.5))


def mix_locations(prediction, truth, operations):
    """Exactly half the examples use jittered labels for present features."""
    n = len(operations)
    teacher = torch.randperm(n, device=operations.device)[:, None] < n // 2
    active = teacher & (operations[:, CUT] != NULL)
    rim = teacher & (operations[:, 2:4] != NULL)
    return Locations(
        torch.where(active, truth.view, prediction.view),
        torch.where(active[..., None], truth.xy + 1.5 * torch.randn_like(truth.xy), prediction.xy),
        torch.where(
            active,
            truth.diameter * torch.empty_like(truth.diameter).uniform_(0.8, 1.25),
            prediction.diameter,
        ),
        torch.where(
            rim, truth.rim * torch.empty_like(truth.rim).uniform_(0.8, 1.25), prediction.rim
        ),
    )


def channels(pixels, values):
    valid = pixels.isfinite()
    span = values[:, 1:4].repeat(1, 2)[:, :, None, None]
    depth = pixels.float().nan_to_num() * span
    relief = ((0.5 * span - depth) / 5).clamp(-1, 1) * valid
    return torch.stack([depth, valid, relief], 2)


def _sample(images, view, xy, diameter_mm, ring):
    """Mask-weighted bilinear interpolation avoids blending missing rays with depth zero."""
    batch = torch.arange(len(images), device=images.device)[:, None]
    source = images[batch, view].flatten(0, 1)
    grid = ((xy + 0.5) / 64 - 1).flatten(0, 1)
    depth, fraction, relief = F.grid_sample(source, grid, align_corners=False).unbind(1)
    valid = fraction > 1e-5
    depth = depth / fraction.clamp_min(1e-5)
    eligible = valid & ring.reshape(-1, *depth.shape[-2:])
    # In a clipped or oversized opening the ring may have no observed rays.
    use = torch.where(eligible.any((-2, -1), keepdim=True), eligible, valid)
    baseline = depth.masked_fill(~use, torch.nan).flatten(1).nanmedian(1).values.nan_to_num()
    normalized = (depth - baseline[:, None, None]) / diameter_mm.reshape(-1, 1, 1).clamp_min(1e-5)
    return torch.stack([normalized * valid, fraction, relief / fraction.clamp_min(1e-5) * valid], 1)


def _grid(images, width, height):
    y, x = torch.meshgrid(
        *[(torch.arange(n, device=images.device) + 0.5) / n - 0.5 for n in (height, width)],
        indexing="ij",
    )
    return torch.stack([x, y], -1)


def tiles(images, pitch, loc):
    delta = _grid(images, 24, 24) * (2 * loc.diameter).clamp(8, 64)[..., None, None, None]
    xy = loc.xy[..., None, None, :] + delta
    ring = delta.square().sum(-1) > (0.5 * loc.diameter[..., None, None]).square()
    return _sample(images, loc.view, xy, loc.diameter * pitch[:, None], ring)


def strips(images, pitch, size):
    """Eight inward-oriented strips per rim. Reference the interior beyond the rim.

    Use the observed support corner nearest each cap, allowing tapered bodies
    to have different top and bottom widths. Include a small exterior margin.
    """
    support = images[:, _constant(images.device, (0, 1, 3, 4)), 1] > 0
    is_y = _constant(images.device, (False, True, False, True))
    upright = torch.where(is_y[:, None, None], support.transpose(-1, -2), support)
    cap = torch.stack([upright.flip(-2), upright], 1)
    row = cap.any(-1).int().argmax(-1)
    distance = torch.arange(128, device=images.device) - row[..., None]
    width = (cap & ((distance >= 0) & (distance < 6))[..., None]).any(-2)
    left = width.int().argmax(-1)
    right = 127 - width.flip(-1).int().argmax(-1)
    z = torch.stack([127 - row[:, 0], row[:, 1]], 1)
    edge = torch.cat([left, right], 2)
    corners = torch.stack([edge, z.repeat(1, 1, 2)], -1)
    direction = _constant(images.device, ((1.0,) * 4 + (-1.0,) * 4, (-1.0,) * 8)).T
    direction = torch.stack([direction, direction * _constant(images.device, (1.0, -1.0))])
    # Sixteen samples along the cap and eight across it. Each pixel centre
    # spans one native pixel for small rims, expanding for wider ones.
    delta = (_grid(images, 16, 8) + 0.25) * _constant(images.device, (16.0, 8.0))
    delta = delta * (size / 4).clamp(1, 4)[..., None, None, None]
    xy = corners[..., None, None, :] + direction[..., None, None, :] * delta[:, :, None]
    xy = torch.where(is_y.repeat(2)[:, None, None, None], xy.flip(-1), xy)
    view = _constant(images.device, (0, 1, 3, 4)).repeat(4).expand(len(images), -1)
    ring = delta.amin(-1) >= size[..., None, None]
    return _sample(
        images,
        view,
        xy.flatten(1, 2),
        (size * pitch[:, None]).repeat_interleave(8, 1),
        ring.repeat_interleave(8, 1),
    )


def _encoder(area):
    # Per-crop normalization prevents label-centred samples from modifying
    # inference statistics or the predictions for other examples in a batch.
    return nn.Sequential(
        nn.Conv2d(3, 24, 3, padding=1),
        nn.GroupNorm(4, 24),
        nn.SiLU(),
        nn.Conv2d(24, 32, 3, stride=2, padding=1),
        nn.GroupNorm(4, 32),
        nn.SiLU(),
        nn.Conv2d(32, 32, 3, stride=2, padding=1),
        nn.GroupNorm(4, 32),
        nn.SiLU(),
        nn.Flatten(),
        nn.Linear(32 * area, WIDTH),
    )


class Aligned(program.Program):
    side = 8
    yaw_limit = 17
    turned_yaw = True

    def __init__(self, arm):
        if arm not in (*ARMS, FINE_ARM):
            raise ValueError("unknown aligned decoder")
        super().__init__(128, arm="A")
        self.arm = arm
        if arm == FINE_ARM:
            self.side = 16
            # Keep the 16-pixel physical regression unit. Only the image stride
            # and proposal grid change; all eight decoded queries retain local crops.
            self.image[10].stride = (1, 1)
            self.grid = nn.Parameter(torch.randn(1, self.side**2, WIDTH) * 0.08)
            self.sides = torch.tensor(program.SIDE).repeat_interleave(self.side**2)
        self.rounds = {"P3": 2, "P4": 3}.get(arm, 1)
        self.cut_local = _encoder(36)
        self.rim_local = _encoder(8)
        self.attend = nn.Linear(WIDTH, 1)
        self.fuse = nn.Sequential(
            nn.LayerNorm(2 * WIDTH), nn.Linear(2 * WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH)
        )
        self.delta = nn.Linear(WIDTH, program.ARGS, bias=False)
        self.subtype = nn.Linear(WIDTH, 4)
        if arm == "P2+DN":
            self.count_aux = nn.Linear(WIDTH, 9)
            self.proposal = nn.Linear(3, WIDTH)
            swap = torch.arange(len(program.OPS))
            for a, b in PAIRS:
                swap[a], swap[b] = b, a
            self.register_buffer("swap", swap, persistent=False)

    def _joint(self, logits, hidden):
        # The first member stores the family logit. Splitting its probability
        # gives exact family CE + conditional subtype CE under typed supervision.
        result = logits.clone()
        conditional = self.subtype(hidden).unflatten(-1, (2, 2)).log_softmax(-1)
        for i, (a, b) in enumerate(PAIRS):
            result[..., a] = logits[..., a] + conditional[..., i, 0]
            result[..., b] = logits[..., a] + conditional[..., i, 1]
        return result

    def numbers_for(self, outputs, values, operations):
        op, face, count, hidden, *tail = outputs
        ordinary = (op, face, count, hidden[..., :WIDTH], *tail)
        pointers, regression = super().numbers_for(ordinary, values, operations)
        return pointers, regression + hidden[..., WIDTH:]

    @torch.no_grad()
    def _locate(self, outputs, values):
        ops = hierarchical(outputs[0]).argmax(-1)
        pointer, estimate = self.numbers_for(outputs, values, ops)
        # Match the program decoder's source restrictions for positive sizes.
        legal = F.pad(values > 0, (0, 1), value=True)
        for slots, fields in ((CUT, slice(3, 6)), (slice(2, 4), slice(1, 2))):
            pointer[:, slots, fields] = pointer[:, slots, fields].masked_fill(
                ~legal[:, None, None, :], -1e4
            )
        ids = pointer.argmax(-1)
        supplied = F.pad(values, (0, 1)).gather(1, ids.flatten(1)).reshape_as(ids)
        supplied /= 16 * values[:, 7, None, None]
        supplied[:, 4, 0] *= 16 * values[:, 7] / 5
        numbers = torch.where(ids == program.REGRESS, estimate, supplied)
        return locations(ops, outputs[1].argmax(-1), numbers, values)

    def _step(self, previous, images, pitch, loc):
        _, face, count, state, *tail = previous
        hidden = state[..., :WIDTH]
        cuts = self.cut_local(tiles(images, pitch, loc)).reshape(len(images), program.NCUT, WIDTH)
        rims = self.rim_local(strips(images, pitch, loc.rim)).reshape(len(images), 2, 8, WIDTH)
        rims = (self.attend(rims).softmax(2) * rims).sum(2)
        update = torch.zeros_like(hidden)
        update[:, CUT] = self.fuse(torch.cat([hidden[:, CUT], cuts], -1))
        update[:, 2:4] = self.fuse(torch.cat([hidden[:, 2:4], rims], -1))
        hidden = hidden + update
        residual = state[..., WIDTH:] + self.delta(update)
        logits = self.operation(hidden).masked_fill(self.forbidden, -1e4)
        op = self._joint(logits, hidden)
        return (op, face, count, torch.cat([hidden, residual], -1), *tail)

    def _run(self, pixels, values, hints, anchors, labels=None):
        op, face, count, hidden, *tail = super().stages(pixels, values, hints, anchors)[0]
        zeros = hidden.new_zeros(*hidden.shape[:-1], program.ARGS)
        stages = [(self._joint(op, hidden), face, count, torch.cat([hidden, zeros], -1), *tail)]
        images = channels(pixels, values)
        assignment = None
        if labels is not None:
            assignment = program._match(stages[0], anchors, labels, self.sides)
            matched = assignment[0]
            ops = matched[..., 0].long()
            truth = locations(ops, matched[..., 1].long(), matched[..., 3 + program.ARGS :], values)
        for refinement in range(self.rounds):
            loc = self._locate(stages[-1], values)
            # The tied third pass always re-samples the actual second estimate.
            if labels is not None and refinement == 0:
                loc = mix_locations(loc, truth, ops)
            stages.append(self._step(stages[-1], images, values[:, 7], loc))
        return stages, assignment

    def stages(self, pixels, values, hints, anchors, *, supervise=False):
        return self._run(pixels, values, hints, anchors)[0]

    def _denoise(self, first, matched, pixels, values):
        # Separate queries never enter the ordinary self-attention path.
        # Corrupt 20% of occupied slots. Empty proposals provide negatives.
        ops = matched[..., 0].long()
        labels = ops[:, CUT]
        occupied = labels != NULL
        corrupt = (torch.rand_like(labels, dtype=torch.float32) < 0.2) & occupied
        empty = ~occupied
        numbers = matched[..., 3 + program.ARGS :].clone()
        noise = torch.randn_like(numbers[:, CUT, 1:3]) * (1.5 / 16)
        numbers[:, CUT, 1:3] += noise
        truth = locations(ops, matched[..., 1].long(), numbers, values)
        pred = self._locate(first, values)
        loc = Locations(
            torch.where(occupied, truth.view, pred.view),
            torch.where(occupied[..., None], truth.xy, pred.xy),
            torch.where(occupied, truth.diameter, pred.diameter),
            pred.rim,
        )
        fake = torch.where(corrupt, self.swap[labels], labels)
        # Empty proposals get an occupied prior too, so no-cut cannot be
        # inferred from a special input token.
        prior = _constant(labels.device, tuple(program.OPS.index(k) for k in program.CUTS))
        fake = torch.where(
            empty, prior[torch.randint(len(prior), labels.shape, device=labels.device)], fake
        )
        coords = torch.cat([(loc.xy - 63.5) / 64, loc.diameter[..., None] / 64], -1)
        hidden = first[3][:, CUT, :WIDTH] + self.condition(fake) + self.proposal(coords)
        local = self.cut_local(tiles(channels(pixels, values), values[:, 7], loc)).reshape_as(
            hidden
        )
        update = self.fuse(torch.cat([hidden, local], -1))
        hidden = hidden + update
        logits = self.operation(hidden).masked_fill(self.forbidden[CUT], -1e4)
        loss = F.cross_entropy(self._joint(logits, hidden).transpose(1, 2), labels)
        offset = F.smooth_l1_loss(
            self.delta(update)[..., 1:3], -noise, beta=0.15, reduction="none"
        ).mean(-1)
        position = (offset * occupied).sum() / occupied.sum().clamp_min(1)
        count = F.cross_entropy(self.count_aux(first[3][:, CUT, :WIDTH].mean(1)), occupied.sum(1))
        return loss + position + count

    def training_loss(self, pixels, values, hints, anchors, labels):
        stages, assignment = self._run(pixels, values, hints, anchors, labels)
        losses = [
            program._stage_loss(self, stage, pixels, values, anchors, labels, assignment=assignment)
            for stage in stages
        ]
        total = torch.stack(losses).mean()
        if self.arm == "P2+DN":
            total = total + 0.5 * self._denoise(stages[0], assignment[0], pixels, values)
        return total
