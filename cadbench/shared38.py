"""Share spatial attention between occupancy, editable recipe and language supervision."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import fusion38 as f, shared38_data as data, view38 as v
from .organic16_mesh import check
from .revise38 import artifacts

q = v.q
SCHEMA = "formacad.private.shared38.v1"


class Shared(nn.Module):
    def __init__(self, field, editor):
        super().__init__()
        self.field = field
        self.editor = editor
        self.queries = nn.Parameter(torch.randn(3, 32) * 0.02)
        self.pool = nn.MultiheadAttention(32, 4, batch_first=True)
        self.project = nn.Linear(32, q.j.WIDTH - 1)

    def connect(self, t, mixed):
        # Registered axial captures leave three observation slots available.
        check(t.shape[1:] == (q.j.NOBS, q.j.WIDTH) and not t[:, 8:].any(), "expected axial inputs")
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
        and obj["vocab"] == q.m.VOCAB
        and tuple(obj["actions"]) == q.m.ACTIONS,
        "incompatible shared checkpoint",
    )
    net = Shared(f.Fusion(), q.j.Joint(obj["size"]))
    net.load_state_dict(obj["weights"])
    check(all(torch.isfinite(p).all() for p in net.parameters()), "invalid weights")
    return net.eval()


@torch.inference_mode()
def generate(net, arrays, instruction, output, step=False):
    words = q.m.tokens(instruction)
    x, t, c, s = data.encode(arrays)
    field, mixed = net.field(torch.from_numpy(x)[None], return_features=True)
    tokens = net.connect(torch.from_numpy(t)[None], mixed)
    record = q.j.reconstruct(
        net.editor, arrays, output, step, features_fn=lambda _: tokens, origin="shared38_estimate"
    )
    r = record["recipe"]
    intent = None
    value = q.m.ASK
    if 1 not in words:
        a = net.editor(tokens, torch.tensor([words]))[0].argmax(1).item()
        intent = q.m.ACTIONS[a]
        value = q.m.target(a, r["channels"], r["through"])
    info = dict(
        review_required=True,
        recipe=r,
        intent=intent,
        status="ask" if value == q.m.ASK else "proposal",
        proposed_through=None if value == q.m.ASK else value,
    )
    info["artifacts"] = artifacts(output)
    q.tools34.save(output / "review.json", info)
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
    f.archive(a.output / "field.npz", prob, c, s, [True] * 3, q.tools34.digest(a.weights))
    print(json.dumps(info))
