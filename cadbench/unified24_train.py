"""Jointly train the shared attention stack while rehearsing loft and language tasks."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from . import geometry21_train, organic16 as o, unified22 as base, unified22_train, unified24 as u
from .organic16_mesh import check


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fit(teacher, geometry, sections, seed, steps):
    torch.manual_seed(seed)
    model = u.Model()
    original = teacher.state_dict()
    model.load_state_dict(original, strict=False)
    shared = [p for k, p in model.named_parameters() if k in original]
    added = [p for k, p in model.named_parameters() if k not in original]
    opt = torch.optim.AdamW([dict(params=shared, lr=0.00005), dict(params=added, lr=0.002)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gx, gm, op, dims, shape = geometry
    words, intents, actions = unified22_train.bank()
    x, y = sections
    for step in range(steps):
        i = torch.randint(len(y), (32,))
        modes = torch.randint(4, (32,))
        mask = torch.stack((modes != 0, modes != 1), 1)
        history = torch.where(torch.rand(32, 8) < 0.5, y[i], -1)
        logits = model.sections(x[i], mask, history)
        labels = torch.stack((y[i] // 4, y[i] % 4), -1)
        topology = F.cross_entropy(logits.reshape(-1, 4), labels.flatten())
        i = torch.randint(len(gx), (16,))
        j = torch.randint(len(words), (16,))
        inputs = gx[i], gm[i], words[j]
        with torch.no_grad():
            old = teacher(*inputs)
        current = model(*inputs)
        operation, size, radii, action, intent = current
        target = dims[i].float()
        replay = (
            F.cross_entropy(operation, op[i])
            + 3 * ((size - target).abs() * (target > 0)).mean()
            + 9 * F.l1_loss(radii, shape[i].float())
            + 0.45 * F.cross_entropy(action, actions[op[i], j])
            + 0.25 * F.cross_entropy(intent, intents[j])
        )
        preserve = sum(F.mse_loss(a, b) for a, b in zip(current, old, strict=True))
        loss = topology + 0.15 * replay + 0.2 * preserve
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(seed, step + 1, float(topology.detach()), flush=True)
    return model.eval()


def run(parents, data, output, cache=None, steps=800):
    check(
        parents
        and len({o.digest(f.read_bytes()) for f in parents}) == len(parents)
        and 1 <= steps <= 5000,
        "invalid training settings",
    )
    output.mkdir(parents=True, exist_ok=True)
    geometry = read(cache) if cache else geometry21_train.dataset(540)
    check(len(geometry[0]) == 1620, "expected standard synthetic geometry training set")
    sets = [read(data / (name + ".pt"))[:2] for name in ("train", "mixed")]
    for (x, y), n in zip(sets, (400, 420), strict=True):
        check(
            x.shape == (n, 2, 8, u.top.WIDTH)
            and torch.isfinite(x).all().item()
            and y.shape == (n, 8)
            and y.dtype == torch.long
            and ((y >= 0) & (y < 16)).all().item(),
            "expected standard synthetic training splits",
        )
    sections = tuple(map(torch.cat, zip(*sets, strict=True)))
    for i, parent in enumerate(parents):
        seed = 2401 + i
        path = output / ("model.pt" if not i else f"seed-{seed}.pt")
        check(not path.exists() and not path.with_suffix(".json").exists(), "choose fresh outputs")
        model = fit(base.load(parent), geometry, sections, seed, steps)
        torch.save(
            dict(
                schema=u.SCHEMA, kinds=base.g.KINDS, intents=base.INTENTS, model=model.state_dict()
            ),
            path,
        )
        o.write(
            path.with_suffix(".json"),
            dict(
                seed=seed,
                steps=steps,
                parameters=sum(p.numel() for p in model.parameters()),
                parent_sha256=o.digest(parent.read_bytes()),
                lofts=540,
                topology=len(sections[0]),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents", type=Path, nargs="+", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--steps", type=int, default=800)
    os.umask(0o077)
    torch.set_num_threads(2)
    run(**vars(p.parse_args()))
