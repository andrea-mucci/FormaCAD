"""Synthetic-only supervision for local occupancy, with held-out shape evaluation."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from torch.nn import functional

import formacad.data.adaptive_examples as adaptive_examples_module
import formacad.models.section_field as section_field_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check


def vessel(rng):
    lobes = int(rng.integers(2, 8))
    twist = rng.uniform(-3, 3)
    phase = rng.uniform(0, 6)
    thin = rng.uniform(0.04, 0.14)
    tilt = rng.uniform(-0.1, 0.1)
    wave = rng.uniform(0.02, 0.08)

    def inside(x, y, z):
        x = x - tilt * z
        r = np.hypot(x, y)
        outer = (
            0.32
            + wave * np.sin(7 * z + phase)
            + 0.035 * np.cos(lobes * np.arctan2(y, x) + twist * z)
        )
        return (abs(z) <= 0.44) & (r < outer) & ((r >= outer - thin) | (z < -0.35))

    return inside


def geometry(rng, kind):
    base = vessel(rng) if kind else adaptive_examples_module.shape(rng)
    axis = rng.permutation(3)
    signs = rng.choice([-1, 1], 3)

    def orient(x, y, z):
        q = (x, y, z)
        return base(*(signs[j] * q[j] for j in axis))

    u = (np.arange(62) + 0.5) / 62 - 0.5
    coarse = orient(*np.ix_(u, u, u))
    lo, hi = (
        np.array([(s.start, s.stop) for s in ndi.find_objects(coarse, max_label=1)[0]]).T / 62 - 0.5
    )

    def solid(q):
        return orient(*(lo + q * (hi - lo)).T)

    return solid


def boundary(solid, inside, outside):
    for _ in range(10):
        mid = (inside + outside) * 0.5
        at = solid(mid)
        inside = np.where(at[:, None], mid, inside)
        outside = np.where(at[:, None], outside, mid)
    return (inside + outside) * 0.5


def sensors(solid, rng, count):
    u = (np.arange(62) + 0.5) / 62
    v = solid(np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)).reshape((62,) * 3)
    pad = np.pad(v, 1)
    faces = []
    front = []
    resolution = rng.integers(20, 63, 3)
    for axis in range(3):
        for sign in (-1, 1):
            ijk = np.argwhere(v & ~np.roll(pad, -sign, axis)[1:-1, 1:-1, 1:-1])
            faces.append(np.column_stack((ijk, np.full(len(ijk), axis), np.full(len(ijk), sign))))
        # Resample projected rays at coarser pitch to simulate unequal spans.
        i, j = [k for k in range(3) if k != axis]
        a, b = np.meshgrid(
            *[(np.floor(u * resolution[k]) + 0.5) / resolution[k] for k in (i, j)], indexing="ij"
        )
        rays = np.zeros((62**2, 3))
        rays[:, i] = a.ravel()
        rays[:, j] = b.ravel()
        q = np.repeat(rays, 62, axis=0)
        q[:, axis] = np.tile(u, len(rays))
        mask = solid(q).reshape(-1, 62)
        hit = mask.any(1)
        start = rays[hit]
        start[:, axis] = u[61 - mask[hit, ::-1].argmax(1)]
        end = start.copy()
        end[:, axis] += 1 / 62
        image = np.full(len(rays), -np.inf)
        image[hit] = boundary(solid, start, end)[:, axis]
        front.append(image.reshape(62, 62))
    faces = np.concatenate(faces)
    chosen = faces[rng.integers(len(faces), size=count * 2)]
    a = (chosen[:, :3] + rng.random((len(chosen), 3))) / 62
    direction = np.eye(3)[chosen[:, 3]] * chosen[:, 4, None]
    a[np.arange(len(a)), chosen[:, 3]] = (chosen[np.arange(len(a)), chosen[:, 3]] + 0.5) / 62
    b = a + direction / 62
    hit = solid(a) & ~solid(b)
    pts = boundary(solid, a[hit], b[hit])
    # Finite differences of a binary indicator give quantized outward normals.
    # Average over a small ball to better represent smooth faces.
    offsets = rng.normal(size=(96, 3))
    offsets = np.vstack((offsets, -offsets))
    normals = -(
        solid((pts[:, None] + 0.003 * offsets).reshape(-1, 3)).reshape(len(pts), -1) @ offsets
    )
    length = np.linalg.norm(normals, axis=1)
    keep = np.flatnonzero(length > 0)[:count]
    check(len(keep) == count, "insufficient synthetic samples")
    return pts[keep], normals[keep] / length[keep, None], front


def sample(index, test=False):
    rng = np.random.default_rng([26, int(test), index])
    solid = geometry(rng, index % 2)
    obs = sensors(solid, rng, 1024 if test else int(rng.choice([1536, 2048, 3072])))
    q = section_field_module.grid().reshape(-1, 3)
    y = solid(q)
    key = hashlib.sha256(np.packbits(y).tobytes()).hexdigest()
    if not test:
        idx = rng.choice(len(q), 4096, replace=False)
        q, y = q[idx], y[idx]
    return section_field_module.evidence(*obs, q), y, key


def fit(x, y, steps=1200):
    torch.manual_seed(2601)
    model = section_field_module.Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    for _ in range(steps):
        idx = torch.randint(len(y), (1024,))
        loss = functional.binary_cross_entropy_with_logits(model(x[idx]).flatten(), y[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def run(output):
    output.mkdir(parents=True)
    seen = set()

    def get(i, test=False):
        x, y, key = sample(i, test)
        check(key not in seen, "duplicate synthetic occupancy")
        seen.add(key)
        return x, y

    rows = []
    for i in range(160):
        rows.append(get(i))
        if i % 10 == 0:
            print("train", i, flush=True)
    x, y = [torch.from_numpy(np.concatenate(v)).float() for v in zip(*rows, strict=True)]
    model = fit(x, y)
    torch.save(
        dict(schema=section_field_module.SCHEMA, model=model.state_dict()), output / "model.pt"
    )
    print("saved", flush=True)
    model = section_field_module.load(output / "model.pt")
    results = []
    for i in range(40):
        x, y = get(i, True)
        with torch.inference_mode():
            m = model(torch.from_numpy(x)).flatten().numpy() >= 0
        point = x[:, 0] > 0.5
        depth = x[:, 13] > 0.5
        results.append(
            {
                k: float((v & y).sum() / (v | y).sum())
                for k, v in [
                    ("points", point),
                    ("depth", depth),
                    ("intersection", point & depth),
                    ("learned", m),
                ]
            }
        )
    scores = {}
    for name, subset in [("all", results), ("bores", results[::2]), ("vessels", results[1::2])]:
        scores[name] = {k: float(np.mean([r[k] for r in subset])) for k in results[0]}
    sources_module.write(
        output / "summary.json",
        dict(
            train=160,
            test=40,
            seed=2601,
            steps=1200,
            parameters=sum(p.numel() for p in model.parameters()),
            mean_grid_iou=scores,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "old": "adaptive_examples_module",
        "field": "section_field_module",
        "o": "sources_module",
    },
)
