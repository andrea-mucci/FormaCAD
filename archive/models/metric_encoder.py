"""Grow the private Gen-39 joint transformer with a function-preserving initialization."""

import formacad.models.channel_edits as channel_edits_module
import formacad.models.channel_encoder as channel_encoder_module
import formacad.models.fusion as fusion_module
import formacad.models.intent_encoder as intent_encoder_module  # noqa: F401  (legacy module export)
import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn

import formacad.models.late_fusion as late_fusion_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.private.shared40.v1"
SIZES = ("compact", "large")
WIDTHS = {"compact": 1, "large": 2, **{f"wide{i}": i for i in range(3, 17)}}


class Editor(channel_encoder_module.Joint):
    """Keep the parent attention mask. Scale head count without changing head width."""

    def __init__(self, size):
        super().__init__("scaled")
        check(size in WIDTHS, "unknown size")
        self.size = size
        if WIDTHS[size] > 1:
            d = 192 * WIDTHS[size]
            self.text = nn.Embedding(len(channel_edits_module.VOCAB) + 2, d, padding_idx=0)
            self.obs = nn.Linear(channel_encoder_module.WIDTH, d)
            self.pos = nn.Parameter(torch.zeros(1, self.pos.size(1), d))
            self.blocks = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d, d // 48, 2 * d, 0.05, "gelu", batch_first=True, norm_first=True
                ),
                4,
                norm=nn.LayerNorm(d),
                enable_nested_tensor=False,
            )
            self.geometry = nn.Linear(d, self.geometry.out_features)
            self.action = nn.Linear(d, len(channel_edits_module.ACTIONS))
        else:
            d = 192
        layer = nn.TransformerEncoderLayer(
            d, d // 48, 2 * d, 0.05, "gelu", batch_first=True, norm_first=True
        )
        # Insert a residual identity immediately before the final normalization.
        for head in (layer.self_attn.out_proj, layer.linear2):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.blocks.layers.append(layer)
        self.blocks.num_layers += 1


def expand(key, v, target):
    if target.shape == v.shape:
        return v
    if key == "pos":
        return v.repeat(1, 1, target.size(-1) // v.size(-1))
    rows = target.size(0) // v.size(0)
    if key.endswith(("in_proj_weight", "in_proj_bias")):
        # Repeat the heads within Q, K and V independently.
        return torch.cat(
            [
                part.repeat(rows, rows) / rows if v.ndim == 2 else part.repeat(rows)
                for part in v.chunk(3)
            ]
        )
    if v.ndim == 1:
        return v.repeat(rows)
    cols = target.size(1) // v.size(1)
    if key == "text.weight":
        return v.repeat(1, cols)
    return v.repeat(rows, cols) / cols


class Shared(late_fusion_module.Shared):
    def __init__(self, size):
        super().__init__(fusion_module.Fusion(), Editor(size), True)

    @torch.no_grad()
    def inherit(self, parent):
        check(
            parent.connected and parent.editor.size == "scaled", "expected connected scaled parent"
        )
        target = self.state_dict()
        for k, v in parent.state_dict().items():
            target[k].copy_(expand(k.removeprefix("editor."), v, target[k]))
        # Start with the measured section probabilities. Learn local log-odds corrections.
        nn.init.zeros_(self.decode[0].weight)
        nn.init.zeros_(self.decode[0].bias)
        return self

    def bridge(self, t, planes):
        obs, delta, state = super().bridge(t, planes)
        return obs, torch.logit(planes[:, :2], eps=0.015) + delta, state


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(
        obj["schema"] == SCHEMA
        and obj["private"] is True
        and obj["redistribution"] == obj["weight_release"] == "deny"
        and obj["vocab"] == channel_edits_module.VOCAB
        and tuple(obj["actions"]) == channel_edits_module.ACTIONS,
        "incompatible or unrestricted checkpoint",
    )
    net = Shared(obj["size"])
    net.load_state_dict(obj["weights"])
    check(all(torch.isfinite(p).all() for p in net.parameters()), "nonfinite checkpoint")
    return net.eval()


def generate(weights, observations, instruction, output, step=False):
    return late_fusion_module.draft(
        load(weights), "shared40_estimate", weights, observations, instruction, output, step
    )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "observations", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--step", action="store_true")
    a = p.parse_args()
    print(json.dumps(generate(**vars(a))))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"base": "late_fusion_module", "q": "intent_encoder_module"}
)
