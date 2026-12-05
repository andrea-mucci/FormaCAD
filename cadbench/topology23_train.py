"""Train a two-stream section predictor on deterministic implicit solids."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from . import topology23 as top

FAMILIES = ("body", "bores", "fork", "handle", "prongs")
SEEDS = (2301, 2302, 2303)


def field(rng, family, shift):
    # Parameters are drawn once per design, then reused at both resolutions.
    angle = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    phase = rng.uniform(0, 2 * np.pi)
    fork = rng.uniform(0.17, 0.55)
    start = rng.uniform(0.13, 0.30)
    end = rng.uniform(0.66, 0.87)
    radius = rng.uniform(0.14, 0.21)
    n = int(rng.integers(1, 4))
    floors = rng.uniform(0.0, 0.72, n)
    floors[rng.random(n) < 0.35] = -1
    reverse = rng.random() < 0.25

    def solid(a, b, z):
        z = 1 - z if reverse else z
        curl = 0.05 * np.sin(phase + z * 6)
        x = (a - 0.5) * c + (b - 0.5) * s - curl
        y = -(a - 0.5) * s + (b - 0.5) * c

        def oval(x, y, w, h):
            a, b = (x / w) ** 2, (y / h) ** 2
            return a * a + b * b <= 1 if shift else a + b <= 1

        if family in ("body", "bores"):
            m = oval(x, y, 0.38 + curl * 0.35, 0.26 + curl)
            if family == "bores":
                for offset, floor in zip((np.arange(n) - (n - 1) / 2) * 0.19, floors, strict=True):
                    m = m & ~((z > floor) & oval(x - offset, y, 0.15 / n, 0.115))
            return m
        if family == "handle":
            m = oval(x + 0.17, y, radius * 0.75, 0.17)
            # A bowed side loop meets the stem at both ends.
            span = 0.43 * np.sqrt(np.maximum(0, 1 - ((2 * z - start - end) / (end - start)) ** 2))
            m = m | ((z >= start) & (z <= end) & oval(x + 0.17 - span, y, 0.085, 0.09))
            # Round off junctions so finite sampling cannot disconnect the loop.
            for level in (start, end):
                m = m | ((abs(z - level) < 0.035) & oval(x, y, 0.25, 0.09))
            if shift:
                m = m & ~oval(x + 0.17, y, 0.048, 0.065)
            return m
        count = 2 if family == "fork" else 3
        spread = 0.295 * np.clip((z - fork + 0.24) / 0.55, 0, 1)
        w = radius * (0.8 if count == 2 else 0.54)
        m = np.zeros(np.broadcast_shapes(x.shape, y.shape, z.shape), bool)
        for offset in np.linspace(-1, 1, count):
            arm = oval(x - offset * spread, y, w, 0.12)
            if shift and count == 2:
                arm = arm & ~((z > 0.77) & oval(x - offset * spread, y, w * 0.48, 0.052))
            m |= arm
        return m

    return solid


def example(index, split):
    family = FAMILIES[index % len(FAMILIES)]
    rng = np.random.default_rng([23, ("train", "test", "shift").index(split), index])
    u = (np.arange(62) + 0.5) / 62
    for _ in range(64):
        solid = field(rng, family, split == "shift")
        v = solid(u[:, None, None], u[None, :, None], u[None, None, :])
        if ndi.label(v)[1] == 1:
            break
    else:
        raise ValueError("disconnected grid")
    return render(solid, v, rng, family)


def render(solid, v, rng, family):
    """Render an implicit field and its connected 62 cubed occupancy grid."""
    u = (np.arange(62) + 0.5) / 62
    # Sample exposed faces. Smoothed outward normals reduce stair-step artifacts.
    pad = np.pad(v, 1)
    normals = -np.stack(np.gradient(ndi.gaussian_filter(pad.astype(float), 1)), axis=-1)[
        1:-1, 1:-1, 1:-1
    ]
    faces = []
    for axis in range(3):
        for sign in (-1, 1):
            mask = v & ~np.roll(pad, -sign, axis)[1:-1, 1:-1, 1:-1]
            ijk = np.argwhere(mask)
            face = np.full((len(ijk), 3), np.nan)
            face[:, axis] = (sign + 1) / 2
            faces.append(np.column_stack((ijk, face)))
    faces = np.concatenate(faces)
    samples = faces[rng.integers(len(faces), size=8192)]
    offsets = np.where(np.isnan(samples[:, 3:]), rng.random((len(samples), 3)), samples[:, 3:])
    points = (samples[:, :3] + offsets) / 62
    normals = normals[tuple(samples[:, :3].astype(int).T)]
    front = [
        np.where(v, (u + 0.5 / 62).reshape([62 if j == i else 1 for j in range(3)]), -np.inf).max(i)
        for i in range(3)
    ]
    x = top.features(points, normals, front)
    grid = (np.arange(128) + 0.5) / 128
    masks = solid(grid[None, :, None], grid[None, None, :], top.HEIGHTS[:, None, None])
    y = [4 * a + b for a, b in map(top.counts, masks)]
    return x, y, family, hashlib.sha256(v.tobytes()).digest()


def data(split, n, seen):
    rows = []
    for i in range(n):
        x, y, family, key = example(i, split)
        top.check(key not in seen, "repeated occupancy grid")
        seen.add(key)
        rows.append((x, y, family))
    x, y, f = zip(*rows, strict=True)
    return torch.tensor(np.stack(x)), torch.tensor(y), np.asarray(f)


def fit(x, y, seed, steps):
    torch.manual_seed(seed)
    model = top.Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    for _ in range(steps):
        idx = torch.randint(len(y), (32,))
        m = torch.randint(4, (32,))
        logits = model(x[idx], torch.stack((m != 0, m != 1), 1))
        labels = torch.stack((y[idx] // 4, y[idx] % 4), dim=-1)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), labels.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
    return model.eval()


def scores(pred, y):
    ok = pred == y
    return dict(
        designs=len(y),
        exact_designs=int(ok.all(1).sum()),
        correct_sections=int(ok.sum()),
        correct_components=int(((pred // 4) == (y // 4)).sum()),
        correct_holes=int(((pred % 4) == (y % 4)).sum()),
    )


@torch.inference_mode()
def evaluate(model, modal, x, y, f):
    predictions = {"train_mode": modal.expand_as(y)}
    predictions.update(top.profiles(model, x))
    predictions["both"] = predictions.pop("network")
    return {
        k: {
            "all": scores(p, y),
            "families": {name: scores(p[f == name], y[f == name]) for name in FAMILIES},
        }
        for k, p in predictions.items()
    }


def run(output, train=800, test=150, steps=800):
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    x, y, _ = data("train", train, seen)
    modal = y.mode(0).values
    report = dict(
        schema=top.SCHEMA,
        train=train,
        steps=steps,
        batch=32,
        modal=top.unpack(modal.numpy()),
        seeds={},
    )
    for seed in SEEDS:
        model = fit(x, y, seed, steps)
        report["parameters"] = sum(p.numel() for p in model.parameters())
        path = output / ("model.pt" if seed == SEEDS[0] else f"seed-{seed}.pt")
        torch.save(dict(schema=top.SCHEMA, model=model.state_dict(), modal=modal.tolist()), path)
        print("fit", seed, flush=True)
    for split in ("test", "shift"):
        batch = data(split, test, seen)
        for seed in SEEDS:
            model = top.load(output / ("model.pt" if seed == SEEDS[0] else f"seed-{seed}.pt"))
            report["seeds"].setdefault(str(seed), {})[split] = evaluate(model, modal, *batch)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    run(args.output)
