"""Scan-frame set decoders. Preserve the original 16-pixel regression unit in every arm."""

import torch
from torch import nn

from formacad.models import aligned, checkpoint, program

VERSION = "scan-frame-detail-v1"
ARMS = ("A8", "A16", "AR", "B")
GEN59_ARMS = (*aligned.ARMS, "AR")


def create(arm):
    return aligned.Aligned(arm) if arm in (*aligned.ARMS, aligned.FINE_ARM) else Detail(arm)


def anchors(bank, grid):
    """All proposal centres in local face coordinates, relative to measured stock."""
    t = (torch.arange(grid, device=bank.device) + 0.5) * (8 / grid) - 4
    y, x = torch.meshgrid(t, t, indexing="ij")
    xy = torch.stack([x.flatten(), y.flatten()], 1)
    per_view = torch.stack([xy, xy.flip(1), xy] * 2)
    offsets = bank[:, 9:12] / (bank[:, 7:8] * bank[:, 8:9] / 8)
    return (per_view - offsets[:, program.AXES.tolist()][:, :, None]).flatten(1, 2)


def windows(features, view, row, col, height, width):
    """Gather zero-padded local tiles without replicating the entire image per proposal."""
    n, _, _, h, w = features.shape
    device = features.device
    y = row[..., None, None] + torch.arange(height, device=device)[:, None] - height // 2
    x = col[..., None, None] + torch.arange(width, device=device) - width // 2
    batch = torch.arange(n, device=device)[:, None, None, None]
    valid = (y >= 0) & (x >= 0) & (y < h) & (x < w)
    tiles = features.movedim(2, -1)[
        batch, view[..., None, None], y.clamp(0, h - 1), x.clamp(0, w - 1)
    ]
    return (tiles * valid[..., None]).permute(0, 1, 4, 2, 3)


def corners(features, mask):
    """Two silhouette corner strips per rim in each lateral view, oriented inward.

    The Y-camera raster has Z along columns. Transpose it to match the X camera.
    Use support extrema alone, including in the presence of dropout and tilt.
    """
    sides = [0, 1, 3, 4]

    def upright(tensor):
        return torch.stack(
            [tensor[:, v].transpose(-1, -2) if v in (1, 4) else tensor[:, v] for v in sides], 1
        )

    lateral = upright(features)
    support = upright(mask)
    occupied_y, occupied_x = support.any(-1).int(), support.any(-2).int()
    top = 64 - occupied_y.flip(-1).argmax(-1) // 2
    bottom = occupied_y.argmax(-1) // 2
    left = occupied_x.argmax(-1) // 2
    right = 64 - occupied_x.flip(-1).argmax(-1) // 2
    views = torch.arange(4, device=mask.device).expand_as(left)
    strips = []
    for z, flip in ((top, True), (bottom, False)):
        y = z - 4 if flip else z + 4
        low = windows(lateral, views, y, left + 6, 12, 16)
        high = windows(lateral, views, y, right - 6, 12, 16).flip(-1)
        pair = torch.cat([low, high], dim=1)
        strips.append(pair.flip(-2) if flip else pair)
    return torch.stack(strips, 1)


def _pool(channels):
    return nn.Sequential(
        *program._conv(channels, 32, 2),
        *program._conv(32, 48, 2),
        nn.AdaptiveAvgPool2d((3, 3)),
        nn.Flatten(),
        nn.Linear(48 * 9, program.WIDTH),
    )


class Detail(program.Program):
    yaw_limit = 17
    turned_yaw = True

    def __init__(self, arm):
        if arm not in ARMS:
            raise ValueError("unknown detail arm")
        super().__init__(128, arm="B" if arm == "B" else "A")
        self.arm = arm
        self.side = 16 if arm == "A16" else 8
        if arm == "A16":
            self.image[10].stride = (1, 1)
            self.grid = nn.Parameter(torch.randn(1, 256, program.WIDTH) * 0.08)
            self.sides = torch.tensor(program.SIDE).repeat_interleave(256)
        if arm == "AR":
            self.fine = nn.Sequential(*program._conv(3, 12, 2))
            self.cut_detail = _pool(12)
            self.rim_detail = _pool(12)

    def refine(self, hidden, pixels, values, top):
        if self.arm != "AR":
            return hidden
        n = len(hidden)
        valid = torch.isfinite(pixels)
        depth = pixels.float().nan_to_num()
        scale = values[:, 1:4].repeat(1, 2)[:, :, None, None]
        relief = (((0.5 - depth) * scale / 5).clamp(-1, 1)) * valid
        channels = torch.stack([depth, valid, relief], 2)
        features = self.fine(channels.flatten(0, 1)).reshape(n, 6, 12, 64, 64)
        tiles = windows(features, top // 64, (top // 8 % 8) * 8 + 4, (top % 8) * 8 + 4, 32, 32)
        strips = corners(features, valid)
        cuts = self.cut_detail(tiles.flatten(0, 1)).reshape(n, program.NCUT, -1)
        rims = self.rim_detail(strips.flatten(0, 2)).reshape(n, 2, 8, -1).mean(2)
        out = hidden.clone()
        out[:, program.CUT] += cuts
        out[:, 2:4] += rims
        return out


@torch.inference_mode()
def predict(model, views):
    return predict_passes(model, views)[-1]


@torch.inference_mode()
def predict_passes(model, views):
    """All typed drafts from one invocation, including the coarse subtype prediction."""
    from formacad.eval.scan_frame import canonical

    if model.arm == "B":
        return [canonical(program.predict(model, views))]
    return _run_passes(model, views, canonical, False)[0]


@torch.inference_mode()
def predict_with_proposals(model, views):
    """Return all drafts and ranked proposal evidence from exactly one model call.

    Top twelve is a diagnostic of dense first-pass scores. Only the eight
    selected proposals enter the decoder. No target is needed for either.
    """
    from formacad.eval.scan_frame import canonical

    if model.arm not in ("P2", aligned.FINE_ARM):
        raise ValueError("proposal diagnostics require P2 or T1")
    return _run_passes(model, views, canonical, True)


def _run_passes(model, views, canonical, include_proposals):
    pixels, bank, hints, _ = program._input(views)
    device = next(model.parameters()).device
    values = torch.tensor(bank, device=device, dtype=torch.float32)[None]
    stages = model.stages(
        torch.tensor(pixels, device=device, dtype=torch.float32)[None],
        values,
        torch.tensor(hints, device=device)[None],
        anchors(values, model.side),
    )
    proposals = None
    if include_proposals:
        scores, selected = stages[0][-2:]
        # Keep the actual first eight on ties. Resolve the diagnostic extension
        # on remaining cells without feeding four additional queries to the model.
        rest = scores.scatter(1, selected, -torch.inf).topk(4, dim=1).indices
        proposals = dict(
            side=model.side,
            cells=torch.cat([selected, rest], 1)[0].tolist(),
            origin_mm=bank[9:12].tolist(),
        )
    return [_decode(model, stage, values, bank, canonical) for stage in stages], proposals


def _decode(model, outputs, values, bank, canonical):
    op = outputs[0]
    if model.arm in (*aligned.ARMS, aligned.FINE_ARM):
        if not torch.isfinite(op).all():
            raise ValueError("nonfinite model prediction")
        op = aligned.hierarchical(op).nan_to_num(neginf=-1e30)
    decoded = (op, *outputs[1:3], *model.numbers_for(outputs, values, op.argmax(-1)))
    if not all(torch.isfinite(item).all() for item in decoded):
        raise ValueError("nonfinite model prediction")
    rows = program.decode([item[0].cpu().numpy() for item in decoded], bank, yaw_limit=17)
    try:
        return canonical(rows)
    except ValueError:
        # Keep invalid drafts for per-feature diagnostics and the attempted denominator.
        return rows


def load(path, device="cpu"):
    record = torch.load(path, map_location="cpu", weights_only=True)
    arm = record.get("arm")
    model, _ = checkpoint.restore_record(
        record, lambda: create(arm), version=VERSION, arm=arm, operations=list(program.OPS)
    )
    return model.to(device)
