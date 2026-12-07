"""Shared point and depth transformer for advisory 32³ material reconstruction."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

import formacad.models.edit_field as edit_field_module
import formacad.data.fusion_examples as fusion_examples_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.private.fusion38.v1"


def euler(p):
    """Expected local Euler contributions on the occupied voxel-centre complex.

    Vertices are occupied centres, edges join face neighbours, and a square
    or cube exists only when all its vertices are occupied. Positive-axis
    anchoring counts each cell once. Products assume independent Bernoulli sites.
    """
    a = functional.pad(p, (0, 1, 0, 1, 0, 1))

    def corner(i, j, k):
        return a[..., i : i + p.size(-3), j : j + p.size(-2), k : k + p.size(-1)]

    x, y, z = corner(1, 0, 0), corner(0, 1, 0), corner(0, 0, 1)
    xy, xz, yz = corner(1, 1, 0), corner(1, 0, 1), corner(0, 1, 1)
    return p * (
        1
        - x
        - y
        - z
        + x * y * xy
        + x * z * xz
        + y * z * yz
        - x * y * z * xy * xz * yz * corner(1, 1, 1)
    )


def objective(logits, target, topology):
    p = logits.sigmoid()
    dice = 1 - (2 * (p * target).sum((1, 2, 3)) + 1) / (
        p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1
    )
    loss = functional.binary_cross_entropy_with_logits(logits, target) + 0.25 * dice.mean()
    if topology:
        loss = loss + (euler(p) - euler(target)).abs().mean()
    return loss


def block(src, dst, stride=1):
    return nn.Sequential(nn.Conv3d(src, dst, 3, stride, 1), nn.GroupNorm(4, dst), nn.SiLU())


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = edit_field_module.model().requires_grad_(False)
        self.points = nn.Sequential(nn.Conv3d(25, 8, 1), nn.SiLU(), block(8, 8))
        self.rays = nn.Sequential(nn.Conv3d(12, 8, 1), nn.SiLU(), block(8, 8))
        self.down = block(17, 16, 2)
        self.tokens = nn.Conv3d(8, 32, 1)
        self.position = nn.Parameter(torch.randn(1, 64, 32) * 0.02)
        self.modality = nn.Parameter(torch.randn(2, 1, 32) * 0.02)
        self.attention = nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True)
        self.context = nn.Conv3d(64, 8, 1)
        self.up = block(24, 12)
        self.head = nn.Sequential(block(29, 12), block(12, 8), nn.Conv3d(8, 1, 1))

    def forward(self, x, *, attention=True, return_features=False):
        # B × 32768 × 49. Frozen scalar prior and joint spatial refinement.
        base = self.prior(x[:, :, :37]).reshape(-1, 1, 32, 32, 32)
        v = x.transpose(1, 2).reshape(-1, 49, 32, 32, 32).clamp(-5, 5)
        p = self.points(torch.cat([v[:, :13], v[:, 24:36]], 1))
        d = self.rays(v[:, 37:])
        skip = torch.cat([p, d, base.clamp(-5, 5)], 1)
        low = self.down(skip)
        tokens = torch.cat(
            [
                self.tokens(functional.avg_pool3d(a, 8)).flatten(2).transpose(1, 2)
                + self.position
                + self.modality[i]
                for i, a in enumerate((p, d))
            ],
            1,
        )
        mixed = self.attention(tokens) if attention else tokens
        context = self.context(
            mixed.reshape(-1, 2, 64, 32).transpose(2, 3).reshape(-1, 64, 4, 4, 4)
        )
        low = self.up(torch.cat([low, functional.interpolate(context, size=16)], 1))
        correction = self.head(torch.cat([skip, functional.interpolate(low, size=32)], 1))
        logits = (base.clamp(-6, 6) + correction).squeeze(1)
        return (logits, mixed) if return_features else logits


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        state.get("schema") == SCHEMA
        and state.get("private") is True
        and state.get("weight_release") == "deny"
        and state.get("redistribution") == "deny",
        "wrong checkpoint or missing restrictions",
    )
    model = Fusion()
    model.load_state_dict(state["model"])
    return model.eval()


def archive(output, probability, center, span, available, digest):
    check(
        probability.shape == (32,) * 3
        and np.isfinite(probability).all()
        and ((probability >= 0) & (probability <= 1)).all(),
        "invalid field",
    )
    check(
        center.shape == span.shape == (3,)
        and np.isfinite([center, span]).all()
        and (span > 0).all(),
        "invalid frame",
    )
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            probability_zxy=probability,
            center_mm=center,
            span_mm=span,
            available_xyz=np.asarray(available, bool),
            weights_sha256=digest,
            advisory_only=True,
        )


@torch.inference_mode()
def export(weights, observations, output):
    with np.load(observations, allow_pickle=False) as f:
        required = {"points", "normals", "center_mm", "span_mm"}
        check(
            required <= set(f.files) <= required | {"depth_" + axis for axis in "xyz"}
            and len(set(f.files)) == len(f.files),
            "invalid observations",
        )
        cams = [f.get("depth_" + axis) for axis in "xyz"]
        keep = np.asarray([a is not None for a in cams])
        x = fusion_examples_module.inputs(
            *fusion_examples_module.encode(f["points"], f["normals"], cams), keep
        )
        p = load(weights)(torch.from_numpy(x)[None]).sigmoid()[0].numpy()
        archive(
            output,
            p,
            np.asarray(f["center_mm"], float),
            np.asarray(f["span_mm"], float),
            keep,
            sources_module.digest(weights.read_bytes()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "observations", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    export(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "field37": "edit_field_module",
        "data": "fusion_examples_module",
        "o": "sources_module",
    },
)
