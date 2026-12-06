"""Fit a section generator from synthetic geometry and constrained edit requests."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

import formacad.models.edit_generator as edit_generator_module
import formacad.data.edit_examples as edit_examples_module
from formacad.data.sources import write
from formacad.data.mesh_io import check

MODES = (("points",), ("views",), ("points", "views"))


def dataset(count):
    rows = []
    for i in range(count):
        r, ratio, _, arrays = edit_examples_module.example(i)
        for modes in MODES:
            x, present, frame = edit_generator_module.observe(arrays, modes)
            radii = edit_examples_module.radial_target(r, frame)
            rows.append((x, present, radii, i % 3, ratio if i % 3 else 0.69))
    return tuple(torch.tensor(np.asarray(column)) for column in zip(*rows, strict=True))


def train(out, count=360, steps=850):
    check(6 <= count <= 4096 and count % 3 == 0 and 1 <= steps <= 20000, "invalid training budget")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(2020)
    torch.set_num_threads(1)
    x, present, radii, kind, ratio = dataset(count)
    print("Prepared", count, "source shapes", flush=True)
    model = edit_generator_module.Generator()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    phrases = torch.tensor(
        [
            [edit_generator_module.words(s) for s in group[:2]]
            for group in edit_generator_module.PHRASES
        ]
    )
    for step in range(steps):
        idx = torch.randint(len(x), (48,))
        change = torch.rand(len(idx)) < 0.55
        request = torch.randint(3, (len(idx),))
        tokens = phrases[request, torch.randint(2, (len(idx),))] * change[:, None]
        target = torch.where(change, request, kind[idx])
        logits, r, w = model(x[idx], present[idx], tokens)
        loss = (
            functional.cross_entropy(logits, target)
            + 15 * functional.l1_loss(r, radii[idx].float())
            + 3 * functional.l1_loss(w, ratio[idx].float())
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            print(step + 1, float(loss.detach()), flush=True)
    torch.save(
        dict(
            schema=edit_generator_module.SCHEMA,
            vocab=edit_generator_module.VOCAB,
            model=model.state_dict(),
        ),
        out / "model.pt",
    )
    write(
        out / "training.json",
        dict(
            seed=2020,
            sources=count,
            training_harmonics=[2, 4, 6],
            steps=steps,
            batch=48,
            parameters=sum(p.numel() for p in model.parameters()),
            scope="Project-generated surfaces and edit templates only.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=360)
    p.add_argument("--steps", type=int, default=850)
    args = p.parse_args()
    os.umask(0o077)
    train(args.output, args.count, args.steps)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"F": "functional", "g": "edit_generator_module", "data": "edit_examples_module"}
)
