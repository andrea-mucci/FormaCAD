"""Share spatial attention between occupancy, editable recipe and language supervision."""

import formacad.inspect.adapters as adapters_module
import formacad.models.channel_edits as channel_edits_module
import formacad.models.channel_encoder as channel_encoder_module
import formacad.models.intent_encoder as intent_encoder_module  # noqa: F401  (legacy module export)
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

import formacad.models.fusion as fusion_module
import formacad.data.paired_examples as paired_examples_module
import formacad.data.views as views_module  # noqa: F401  (legacy module export)
from formacad.data.mesh_io import check
from formacad.solvers.revision import artifacts

SCHEMA = "formacad.private.shared38.v1"


class Shared(nn.Module):
    def __init__(self, field, editor):
        super().__init__()
        self.field = field
        self.editor = editor
        self.queries = nn.Parameter(torch.randn(3, 32) * 0.02)
        self.pool = nn.MultiheadAttention(32, 4, batch_first=True)
        self.project = nn.Linear(32, channel_encoder_module.WIDTH - 1)

    def connect(self, t, mixed):
        # Registered axial captures leave three observation slots available.
        check(
            t.shape[1:] == (channel_encoder_module.NOBS, channel_encoder_module.WIDTH)
            and not t[:, 8:].any(),
            "expected axial inputs",
        )
        queries = self.queries.expand(len(t), -1, -1)
        z = self.pool(queries, mixed, mixed, need_weights=False)[0]
        tokens = torch.cat((torch.ones_like(t[:, 8:, :1]), self.project(z)), 2)
        return torch.cat((t[:, :8], tokens), 1)

    def forward(self, x, t, words):
        # Only the leading procedural rows have recipes and language labels.
        field, mixed = self.field(x, return_features=True)
        return field, self.editor(self.connect(t, mixed[: len(t)]), words)


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(
        obj["schema"] == SCHEMA
        and obj["private"] is True
        and obj["weight_release"] == obj["redistribution"] == "deny"
        and obj["vocab"] == channel_edits_module.VOCAB
        and tuple(obj["actions"]) == channel_edits_module.ACTIONS,
        "incompatible shared checkpoint",
    )
    net = Shared(fusion_module.Fusion(), channel_encoder_module.Joint(obj["size"]))
    net.load_state_dict(obj["weights"])
    check(all(torch.isfinite(p).all() for p in net.parameters()), "invalid weights")
    return net.eval()


@torch.inference_mode()
def generate(net, arrays, instruction, output, step=False):
    words = channel_edits_module.tokens(instruction)
    x, t, c, s = paired_examples_module.encode(arrays)
    field, mixed = net.field(torch.from_numpy(x)[None], return_features=True)
    tokens = net.connect(torch.from_numpy(t)[None], mixed)
    record = channel_encoder_module.reconstruct(
        net.editor, arrays, output, step, features_fn=lambda _: tokens, origin="shared38_estimate"
    )
    r = record["recipe"]
    intent = None
    value = channel_edits_module.ASK
    if 1 not in words:
        a = net.editor(tokens, torch.tensor([words]))[0].argmax(1).item()
        intent = channel_edits_module.ACTIONS[a]
        value = channel_edits_module.target(a, r["channels"], r["through"])
    info = dict(
        review_required=True,
        recipe=r,
        intent=intent,
        status="ask" if value == channel_edits_module.ASK else "proposal",
        proposed_through=None if value == channel_edits_module.ASK else value,
    )
    info["artifacts"] = artifacts(output)
    adapters_module.save(output / "review.json", info)
    return info, field.sigmoid()[0].numpy(), c, s


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "observations", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--step", action="store_true")
    a = p.parse_args()
    with np.load(a.observations, allow_pickle=False) as arrays:
        info, prob, c, s = generate(load(a.weights), arrays, a.instruction, a.output, a.step)
    fusion_module.archive(
        a.output / "field.npz", prob, c, s, [True] * 3, adapters_module.digest(a.weights)
    )
    print(json.dumps(info))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "f": "fusion_module",
        "data": "paired_examples_module",
        "v": "views_module",
        "q": "intent_encoder_module",
    },
)
