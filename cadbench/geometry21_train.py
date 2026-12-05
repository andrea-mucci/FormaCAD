"""Train shape, topology and opening heads using project-generated solids."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import generate20 as old, geometry21 as g, geometry21_data as data
from .organic16 import write
from .organic16_mesh import check

MODES = (("points",), ("views",), ("points", "views"))


def labels(recipe, frame):
    levels = np.asarray(recipe["levels"])
    outer = np.asarray(recipe["outer"])
    q = np.stack(
        [np.interp(old.LEVELS, levels, y) for y in outer.reshape(len(levels), -1).T], axis=1
    )
    from .generate20_data import radial_target

    return radial_target(dict(outer=q.reshape(5, -1, 2)), frame)


def dataset(count, cache=None):
    rows = []
    for i in range(count):
        if cache is None:
            r, label, arrays = data.example(i)
        else:
            r, label = data.design(i)
            with np.load(cache / f"{i}.npz", allow_pickle=False) as f:
                arrays = dict(f)
        for mode in MODES:
            x, m, frame = g.observe(arrays, mode)
            rows.append(
                (
                    x,
                    m,
                    g.KINDS.index(label["operation"]),
                    [label["ratio"], label["floor"] / 0.2],
                    labels(r, frame),
                )
            )
    return tuple(torch.as_tensor(np.array(c)) for c in zip(*rows, strict=True))


def fit(inputs, size, steps):
    torch.manual_seed(2101)
    model = g.Model(size)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001 if size == "small" else 0.0005)
    x, m, op, dims, shape = inputs
    rng = torch.Generator().manual_seed(21)
    for step in range(steps):
        i = torch.randint(len(x), (32,), generator=rng)
        logits, sizes, radii = model(x[i], m[i])
        target = dims[i].float()
        loss = (
            F.cross_entropy(logits, op[i])
            + 3 * (((sizes - target).abs() * (target > 0)).mean())
            + 9 * F.l1_loss(radii, shape[i].float())
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            print(size, step + 1, float(loss.detach()), flush=True)
    return model.eval()


def run(output, count=540, steps=600, sizes=("small", "large"), cache=None):
    check(10 <= count <= 4000 and count % 10 == 0 and 1 <= steps <= 5000, "invalid training budget")
    torch.set_num_threads(1)
    output.mkdir(parents=True)
    inputs = dataset(count, cache)
    for size in sizes:
        model = fit(inputs, size, steps)
        name = "model" if size == "small" else size
        torch.save(
            dict(schema=g.SCHEMA, kinds=g.KINDS, size=size, model=model.state_dict()),
            output / (name + ".pt"),
        )
        write(
            output / (name + ".json"),
            dict(
                size=size,
                sources=count,
                steps=steps,
                seed=2101,
                batch=32,
                parameters=sum(p.numel() for p in model.parameters()),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=540)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--sizes", nargs="+", choices=list(g.SIZES), default=list(g.SIZES))
    os.umask(0o077)
    run(**vars(p.parse_args()))
