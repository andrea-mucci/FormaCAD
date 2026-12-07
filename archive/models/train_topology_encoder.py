"""Jointly train the shared attention stack while rehearsing loft and language tasks."""

import formacad.models.geometry as geometry_module
import formacad.inspect.topology as topology_module
import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional

import formacad.models.train_geometry as train_geometry_module
import formacad.data.sources as sources_module
import formacad.models.section_encoder as section_encoder_module
import formacad.models.train_section_encoder as train_section_encoder_module
import formacad.models.topology_encoder as topology_encoder_module
from formacad.data.mesh_io import check


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def fit(teacher, geometry, sections, seed, steps):
    torch.manual_seed(seed)
    model = topology_encoder_module.Model()
    original = teacher.state_dict()
    model.load_state_dict(original, strict=False)
    shared = [p for k, p in model.named_parameters() if k in original]
    added = [p for k, p in model.named_parameters() if k not in original]
    opt = torch.optim.AdamW([dict(params=shared, lr=0.00005), dict(params=added, lr=0.002)])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gx, gm, op, dims, shape = geometry
    words, intents, actions = train_section_encoder_module.bank()
    x, y = sections
    for step in range(steps):
        i = torch.randint(len(y), (32,))
        modes = torch.randint(4, (32,))
        mask = torch.stack((modes != 0, modes != 1), 1)
        history = torch.where(torch.rand(32, 8) < 0.5, y[i], -1)
        logits = model.sections(x[i], mask, history)
        labels = torch.stack((y[i] // 4, y[i] % 4), -1)
        topology = functional.cross_entropy(logits.reshape(-1, 4), labels.flatten())
        i = torch.randint(len(gx), (16,))
        j = torch.randint(len(words), (16,))
        inputs = gx[i], gm[i], words[j]
        with torch.no_grad():
            old = teacher(*inputs)
        current = model(*inputs)
        operation, size, radii, action, intent = current
        target = dims[i].float()
        replay = (
            functional.cross_entropy(operation, op[i])
            + 3 * ((size - target).abs() * (target > 0)).mean()
            + 9 * functional.l1_loss(radii, shape[i].float())
            + 0.45 * functional.cross_entropy(action, actions[op[i], j])
            + 0.25 * functional.cross_entropy(intent, intents[j])
        )
        preserve = sum(functional.mse_loss(a, b) for a, b in zip(current, old, strict=True))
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
        and len({sources_module.digest(f.read_bytes()) for f in parents}) == len(parents)
        and 1 <= steps <= 5000,
        "invalid training settings",
    )
    output.mkdir(parents=True, exist_ok=True)
    geometry = read(cache) if cache else train_geometry_module.dataset(540)
    check(len(geometry[0]) == 1620, "expected standard synthetic geometry training set")
    sets = [read(data / (name + ".pt"))[:2] for name in ("train", "mixed")]
    for (x, y), n in zip(sets, (400, 420), strict=True):
        check(
            x.shape == (n, 2, 8, topology_module.WIDTH)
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
        model = fit(section_encoder_module.load(parent), geometry, sections, seed, steps)
        torch.save(
            dict(
                schema=topology_encoder_module.SCHEMA,
                kinds=geometry_module.KINDS,
                intents=section_encoder_module.INTENTS,
                model=model.state_dict(),
            ),
            path,
        )
        sources_module.write(
            path.with_suffix(".json"),
            dict(
                seed=seed,
                steps=steps,
                parameters=sum(p.numel() for p in model.parameters()),
                parent_sha256=sources_module.digest(parent.read_bytes()),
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "geometry21_train": "train_geometry_module",
        "o": "sources_module",
        "base": "section_encoder_module",
        "unified22_train": "train_section_encoder_module",
        "u": "topology_encoder_module",
    },
)
