"""Supervise end sections and connect spatial evidence to reviewed fluted edits."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn

from . import shared38 as s
from .organic16_mesh import check
from .revise38 import artifacts

q = s.q
SCHEMA = "formacad.private.shared39.v1"


def sections(grid):
    """First and last occupied z slices in the observed frame, including padded boxes."""
    check(grid.ndim == 4 and tuple(grid.shape[1:]) == (32,) * 3, "expected ZXY grid")
    present = (grid >= 0.5).flatten(2).any(2).long()
    z = torch.stack((present.argmax(1), 31 - present.flip(1).argmax(1)), 1)
    return grid[torch.arange(len(grid), device=grid.device)[:, None], z]


def holes(mask):
    """Count enclosed 8-connected voids in a material section."""
    labels, n = ndimage.label(~np.pad(mask, 1), np.ones((3, 3), bool))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    # Ignore the material label, exterior and isolated one-pixel specks.
    sizes[[0, labels[0, 0]]] = 0
    return int((sizes >= 2).sum())


def evidence(prob):
    ends = sections(prob)
    count = prob.new_tensor([[holes(mask) for mask in row] for row in (ends >= 0.5).cpu().numpy()])
    summary = count.clamp_max(4)[:, :, None, None].expand_as(ends) / 3
    return torch.cat((ends, prob.reshape(-1, 4, 8, 32, 32).mean(2), summary), 1)


class Shared(nn.Module):
    """Freeze the parent field. Train a common section, channel and edit representation."""

    def __init__(self, field, editor, connected):
        super().__init__()
        check(type(connected) is bool, "expected explicit connection flag")
        self.connected = connected
        self.field = field.requires_grad_(False)
        self.editor = editor
        self.stem = nn.Sequential(
            nn.Conv2d(8, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, 2, 1),
        )
        self.pos = nn.Parameter(torch.randn(1, 64, 32) * 0.02)
        self.mix = nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True)
        self.decode = nn.Sequential(nn.Conv2d(32, 32, 1), nn.PixelShuffle(4))
        self.queries = nn.Parameter(torch.randn(3, 32) * 0.02)
        self.pool = nn.MultiheadAttention(32, 4, batch_first=True)
        self.state = nn.Linear(96, len(q.j.STATES))
        self.register_buffer("slots", torch.eye(3, 32) * 0.02, persistent=False)
        self.project = nn.Linear(32, q.j.WIDTH - 1)

    def bridge(self, t, planes):
        # Real rows following the paired prefix have no recipe or language targets.
        check(
            t.shape[1:] == (q.j.NOBS, q.j.WIDTH)
            and 0 < len(t) <= len(planes)
            and not t[:, 8:].any(),
            "expected axial inputs",
        )
        z = self.mix(self.stem(planes).flatten(2).transpose(1, 2) + self.pos)
        maps = self.decode(z.transpose(1, 2).reshape(-1, 32, 8, 8))
        keys = z[: len(t)]
        pooled = self.pool(self.queries.expand(len(t), -1, -1), keys, keys, need_weights=False)[0]
        state = self.state(pooled.flatten(1))
        # The trained control gets three learned constant tokens and the same auxiliary tasks.
        source = pooled if self.connected else pooled * 0
        tokens = self.project(source + self.slots)
        obs = torch.cat((t[:, :8], torch.cat((torch.ones_like(tokens[:, :, :1]), tokens), 2)), 1)
        return obs, maps, state

    def forward(self, x, t, words):
        grid = self.field(x)
        obs, maps, state = self.bridge(t, evidence(grid.sigmoid()))
        return grid, self.editor(obs, words), maps, state


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(
        obj["schema"] == SCHEMA
        and obj["private"] is True
        and obj["redistribution"] == obj["weight_release"] == "deny"
        and obj["vocab"] == q.m.VOCAB
        and tuple(obj["actions"]) == q.m.ACTIONS,
        "incompatible or unrestricted checkpoint",
    )
    net = Shared(s.f.Fusion(), q.j.Joint(obj["size"]), obj["connected"])
    net.load_state_dict(obj["weights"])
    check(all(torch.isfinite(p).all() for p in net.parameters()), "nonfinite checkpoint")
    return net.eval()


@torch.inference_mode()
def generate(weights, observations, instruction, output, step=False):
    return draft(load(weights), "shared39_estimate", weights, observations, instruction, output, step)


@torch.inference_mode()
def draft(net, origin, weights, observations, instruction, output, step=False):
    words = q.m.tokens(instruction)
    with np.load(observations, allow_pickle=False) as a:
        x, t, c, span = s.data.encode(a)
        prob = net.field(torch.from_numpy(x)[None]).sigmoid()
        planes = evidence(prob)
        obs, maps, _ = net.bridge(torch.from_numpy(t)[None], planes)
        record = q.j.reconstruct(
            net.editor, a, output, step, features_fn=lambda _: obs, origin=origin
        )
    r = record["recipe"]
    intent = None
    value = q.m.ASK
    through, channels = (3 * planes[0, -2:, 0, 0]).round().long().tolist()
    conflict = (channels, through) != (r["channels"], r["through"])
    if 1 not in words and any(words) and not conflict:
        action = net.editor(obs, torch.tensor([words]))[0].argmax(1).item()
        intent = q.m.ACTIONS[action]
        value = q.m.target(action, r["channels"], r["through"])
    digest = q.tools34.digest(weights)
    s.f.archive(output / "field.npz", prob[0].numpy(), c, span, [True] * 3, digest)
    np.savez_compressed(
        output / "sections.npz",
        probability_bottom_top_xy=maps.sigmoid()[0].numpy(),
        advisory_only=True,
    )
    review = dict(
        review_required=True,
        recipe=r,
        intent=intent,
        status="ask" if value == q.m.ASK else "proposal",
        proposed_through=None if value == q.m.ASK else value,
        section_counts=[channels, through],
        section_conflict=conflict,
        weights=digest,
        connected=net.connected,
        artifacts=artifacts(output),
    )
    q.tools34.save(output / "review.json", review)
    return review


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "observations", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--step", action="store_true")
    print(json.dumps(generate(**vars(p.parse_args()))))
