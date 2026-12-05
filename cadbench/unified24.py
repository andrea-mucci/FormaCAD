"""One shared attention stack for lofts, editing and autoregressive section counts."""

import torch
from torch import nn
from torch.nn import functional as F

from . import observations23, topology23 as top, unified22 as base
from .organic16_mesh import check

SCHEMA = "formacad.unified24.v1"


class Model(base.Model):
    def __init__(self):
        super().__init__()
        self.size = "unified24"
        w = self.cls.shape[-1]
        self.section_project = nn.Sequential(nn.Linear(top.WIDTH, w), nn.GELU(), nn.Linear(w, w))
        self.level = nn.Parameter(torch.randn(1, 1, 8, w) * 0.04)
        self.sensor = nn.Parameter(torch.randn(1, 2, 1, w) * 0.04)
        self.previous = nn.Embedding(17, 12)
        self.transition = nn.GRUCell(w + 12, 32)
        self.count = nn.Linear(w + 32, 8)

    def sections(self, x, present, history=None, *, prior_bias=True, feedback=True):
        check(
            x.shape[1:] == (2, 8, top.WIDTH)
            and present.shape == (len(x), 2)
            and present.dtype == torch.bool
            and present.any(1).all().item(),
            "invalid section inputs",
        )
        if history is not None:
            check(
                history.shape == (len(x), 8)
                and history.dtype == torch.long
                and ((history >= -1) & (history < 16)).all().item(),
                "invalid teacher history",
            )
        valid = present[:, :, None, None]
        x = torch.where(valid, x, 0.0)
        tokens = self.section_project(x) + self.level + self.sensor
        encoded = self.encoder(
            tokens.flatten(1, 2), src_key_padding_mask=~present.repeat_interleave(8, 1)
        )
        y = self.norm(encoded).reshape_as(tokens)
        pooled = (y * valid).sum(1) / present.sum(1)[:, None, None]
        # A residual prior keeps the measured connected counts available when
        # the learned sequence model encounters a new combination of features.
        raw = torch.where(valid[:, 0], x[:, 0], x[:, 1])
        prior = torch.stack([(raw[:, :, i : i + 4] > 0).sum(-1).clamp_max(3) for i in (0, 7)], -1)
        bias = (1.5 if prior_bias else 0.0) * F.one_hot(prior, 4)
        previous = torch.full((len(x),), 16, dtype=torch.long, device=x.device)
        hidden = x.new_zeros(len(x), 32)
        result = []
        for i in range(8):
            h = pooled[:, i]
            hidden = self.transition(torch.cat((h, self.previous(previous)), 1), hidden)
            logits = self.count(torch.cat((h, hidden), 1)).reshape(-1, 2, 4) + bias[:, i]
            result.append(logits)
            counts = logits.argmax(-1)
            previous = 4 * counts[:, 0] + counts[:, 1]
            if history is not None:
                previous = torch.where(history[:, i] >= 0, history[:, i], previous)
            if not feedback:
                previous = torch.full_like(previous, 16)
        return torch.stack(result, 1)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        state.get("schema") == SCHEMA
        and state.get("kinds") == base.g.KINDS
        and state.get("intents") == base.INTENTS,
        "invalid unified checkpoint",
    )
    model = Model()
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def decode(model, features, modalities=top.MODES):
    check(modalities and set(modalities) <= set(top.MODES), "invalid modalities")
    mask = torch.tensor([[k in modalities for k in top.MODES]])
    return model.sections(torch.from_numpy(features)[None], mask)[0].argmax(-1).tolist()


def predict(model, triangles, modalities=top.MODES):
    return decode(model, top.observe(triangles), modalities)


def predict_registered(model, arrays, modalities=top.MODES):
    return decode(model, observations23.features(arrays), modalities)


def main():
    """Use the shared model for loft reconstruction or a guarded opening edit."""
    import argparse
    import json
    import os
    from pathlib import Path

    import numpy as np

    from . import organic16 as o

    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--instruction", type=Path)
    p.add_argument("--opening-scale", type=float)
    p.add_argument("--native", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    model = load(a.weights)
    with np.load(a.input, allow_pickle=False) as z:
        arrays = dict(z)
    profile = predict_registered(model, arrays)
    text = (
        o.blob(a.instruction.parent, a.instruction.name, 4096).decode().strip()
        if a.instruction
        else None
    )
    result = base.execute(
        model, arrays, a.output, text=text, opening_scale=a.opening_scale, native=a.native
    )
    audit = dict(predicted_source_sections=profile, advisory_only=True)
    o.write(a.output / "sections.json", audit)
    print(json.dumps(dict(decision=result, sections=audit), indent=2))


if __name__ == "__main__":
    main()
