"""Supervise radial corrections with project-generated training contours."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import correct22 as c, geometry21 as g, geometry21_data as data, organic16
from .loft19_sections import cross
from .organic16_mesh import check


def labels(reference, proposal, rows):
    origin = np.asarray(proposal["source"]["origin_in_permuted_mm"])
    z = np.asarray(reference["levels"])
    levels = np.asarray(proposal["levels"])
    h = (levels * proposal["height_mm"] + origin[2]) / reference["height_mm"]
    truth = [np.asarray(x) - origin[:2] for x in [reference["outer"], *reference["openings"]]]
    predicted = [np.asarray(x) for x in [proposal["outer"], *proposal["openings"]]]
    if len(truth) == 3:
        a = predicted[1].mean((0, 1))
        if np.linalg.norm(a - truth[2].mean((0, 1))) < np.linalg.norm(a - truth[1].mean((0, 1))):
            truth[1], truth[2] = truth[2], truth[1]
    for j, ((desc, ray, scale), r, t) in enumerate(zip(rows, predicted, truth, strict=True)):
        centers = r.mean(1)
        heights = h[proposal["floor_index"] :] if j else h
        knots = z[reference["floor_index"] :] if j else z
        hi = np.searchsorted(knots, heights).clip(1, len(knots) - 1)
        f = ((heights - knots[hi - 1]) / (knots[hi] - knots[hi - 1])).clip(0, 1)[:, None, None]
        ring = t[hi - 1] * (1 - f) + t[hi] * f - centers[:, None]
        edge = np.roll(ring, -1, axis=1) - ring
        denom = cross(ray[:, :, None], edge[:, None])
        with np.errstate(invalid="ignore", divide="ignore"):
            radius = cross(ring, edge)[:, None] / denom
            u = cross(ring[:, None], ray[:, :, None]) / denom
        target = np.min(
            np.where((radius > 0) & (u >= -1e-8) & (u <= 1 + 1e-8), radius, np.inf), axis=2
        )
        valid = np.isfinite(target)
        # Approximate the mean sag of a straight edge joining successive vertices.
        with np.errstate(invalid="ignore"):
            bend = 2 * target - np.roll(target, 1, 1) - np.roll(target, -1, 1)
            sag = (bend + target * (2 * np.pi / r.shape[1]) ** 2) / 12
            shift = (target + sag - np.linalg.norm(r - centers[:, None], axis=2)) / scale
        keep = valid & np.isfinite(shift) & (abs(shift) < 0.4) & desc[..., 0].any(-1)
        yield desc[keep], shift[keep].astype(np.float32)


def examples(generator, count):
    x, y = [], []
    failed = 0
    rng = np.random.default_rng(2201)
    for i in range(count):
        ref, label, arrays = data.example(i)
        for refine in (False, True):
            try:
                r, info = g.generate(generator, arrays, refine=refine)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                failed += 1
                continue
            if info["operation"] != label["operation"]:
                failed += 1
                continue
            for features, shift in labels(ref, r, c.features(arrays, r)):
                ix = rng.choice(len(shift), min(96, len(shift)), replace=False)
                x.append(features[ix])
                y.append(shift[ix])
        if (i + 1) % 25 == 0:
            print("Prepared", i + 1, flush=True)
    check(any(len(v) for v in y), "no eligible training vertices")
    return torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y)), failed


def fit(x, y, steps=1800, seed=2201):
    torch.manual_seed(seed)
    model = c.Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(steps):
        if step == int(0.85 * steps):
            opt.param_groups[0]["lr"] = 0.0005
        ix = torch.randint(len(y), (384,))
        loss = torch.nn.functional.smooth_l1_loss(model(x[ix]), y[ix], beta=0.002)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def train(weights, output, count=360, steps=1800):
    check(count > 0 and steps > 0, "positive training counts required")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    x, y, failed = examples(g.load(weights), count)
    model = fit(x, y, steps)
    torch.save(dict(schema=c.SCHEMA, model=model.state_dict()), output / "model.pt")
    organic16.write(
        output / "training.json",
        dict(
            sources=count,
            excluded_proposals=failed,
            vertices=len(y),
            parameters=sum(v.numel() for v in model.parameters()),
            steps=steps,
            seed=2201,
            generator_sha256=organic16.digest(weights.read_bytes()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=360)
    parser.add_argument("--steps", type=int, default=1800)
    os.umask(0o077)
    train(**vars(parser.parse_args()))
