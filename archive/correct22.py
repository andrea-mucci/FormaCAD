"""Learn local radial changes from oriented samples surrounding each editable vertex."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from . import loft19, organic16
from .organic16_mesh import check

SCHEMA = "formacad.correction22.v1"
K = 12
WIDTH = 11


class Model(nn.Module):
    """Each neighbouring tangent plane votes for a shift, with a zero-shift alternative."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2)
        )

    def forward(self, x):
        logits, bias = self.net(x).unbind(-1)
        logits = logits.masked_fill(x[..., 0] == 0, -1e4)
        weight = torch.cat((logits, torch.zeros_like(logits[..., :1])), dim=-1).softmax(-1)[
            ..., :-1
        ]
        return (weight * (x[..., 1] * 0.1 + 0.025 * bias.tanh())).sum(-1)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state["schema"] == SCHEMA, "incompatible correction checkpoint")
    model = Model()
    model.load_state_dict(state["model"])
    return model.eval()


def trajectory(z, levels, centers):
    return np.column_stack([np.interp(z, levels, x) for x in centers.T])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def features(arrays, recipe):
    rings = loft19.validate(recipe)
    check(recipe["schema"] == "formacad.loft19.v1", "polygon loft required")
    frame = recipe["source"]
    origin = np.asarray(frame["origin_in_permuted_mm"], float)
    check(
        frame["local_order"] == [0, 1, 2] and origin.shape == (3,) and np.isfinite(origin).all(),
        "upright source frame required",
    )
    check("points_mm" in arrays and "normals" in arrays, "registered points and normals required")
    points = np.asarray(arrays["points_mm"], float) - origin
    normals = np.asarray(arrays["normals"], float)
    check(
        points.ndim == 2
        and points.shape[1] == 3
        and 16 <= len(points) <= 65536
        and normals.shape == points.shape
        and np.isfinite(points).all()
        and np.allclose(np.linalg.norm(normals, axis=1), 1, atol=0.02),
        "registered points and unit normals required",
    )
    height = recipe["height_mm"]
    z = points[:, 2] / height
    levels = np.asarray(recipe["levels"])
    floor = levels[recipe["floor_index"] :]
    centers = [r.mean(1) for r in rings]
    radii = [np.linalg.norm(r - c[:, None], axis=2) for r, c in zip(rings, centers, strict=True)]
    side = (np.linalg.norm(normals[:, :2], axis=1) > 0.12) & (z >= -0.01) & (z <= 1.01)
    distances = []
    for j, (c, r) in enumerate(zip(centers, radii, strict=True)):
        h = floor if j else levels
        v = points[:, :2] - trajectory(z, h, c)
        alignment = np.sum(unit(v) * normals[:, :2], axis=1) * (-1 if j else 1)
        radius = np.interp(z, h, r.mean(1))
        cost = abs(np.linalg.norm(v, axis=1) - radius) / np.maximum(radius, 1e-6)
        distances.append(np.where((alignment > 0.08) & (z >= h[0] - 0.025), cost, np.inf))
    family = np.argmin(distances, axis=0)
    side &= np.isfinite(np.min(distances, axis=0))
    rows = []
    for j, (r, c, rad) in enumerate(zip(rings, centers, radii, strict=True)):
        h = floor if j else levels
        match = side & (family == j)
        ray = unit(r - c[:, None])
        scale = np.median(rad)
        check(scale > 1e-6, "degenerate radial section")
        desc = np.zeros((*rad.shape, K, WIDTH), np.float32)
        if match.sum() >= K:
            q = points[match]
            n = normals[match] * (-1 if j else 1)
            u = unit(q[:, :2] - trajectory(z[match], h, c))
            tree = cKDTree(np.column_stack((u, 3 * z[match])))
            grid = np.concatenate(
                (ray, np.broadcast_to(3 * h[:, None, None], (*rad.shape, 1))), axis=-1
            )
            dist, ix = tree.query(grid, k=K)
            normal = n[ix]
            denom = np.sum(normal[..., :2] * ray[:, :, None], axis=-1)
            dz = q[ix, 2] - height * h[:, None, None]
            xy = q[ix, :2] - r[:, :, None]
            shift = (
                (np.sum(xy * normal[..., :2], axis=-1) + dz * normal[..., 2])
                / np.maximum(0.1, denom)
                / scale
            )
            tangent = np.stack((-ray[..., 1], ray[..., 0]), axis=-1)
            angle = np.sum(u[ix] * tangent[:, :, None], axis=-1)
            curvature = 2 * r - np.roll(r, 1, 1) - np.roll(r, -1, 1)
            bend = np.sum(curvature * ray, axis=-1) / scale
            valid = (dist < 0.8) & (denom > 0.2) & (abs(shift) < 0.55)
            desc[:] = np.stack(
                np.broadcast_arrays(
                    valid,
                    10 * shift,
                    5 * dist,
                    5 * angle,
                    5 * dz / height,
                    denom,
                    normal[..., 2],
                    10 * bend[..., None],
                    np.pi / r.shape[1],
                    j > 0,
                    rad[..., None] / scale,
                ),
                axis=-1,
            ).clip(-8, 8)
        rows.append((desc, ray, scale))
    return rows


@torch.inference_mode()
def correct(model, arrays, recipe):
    rows = features(arrays, recipe)
    rings = [np.asarray(v) for v in [recipe["outer"], *recipe["openings"]]]
    changes = []
    for desc, ray, scale in rows:
        delta = model(torch.from_numpy(desc)).numpy()
        check(np.isfinite(delta).all(), "invalid learned displacement")
        changes.append(ray * np.clip(delta, -0.35, 0.35)[..., None] * scale)
    report = dict(
        applied=False,
        step_fraction=0.0,
        max_shift_mm=0.0,
        review_required=True,
        scope="Oriented local correction. Opening count, section heights and frame stay fixed. Inspect the resulting solid.",
    )
    if not any(np.any(v) for v in changes):
        return deepcopy(recipe), report
    for fraction in (1.0, 0.5, 0.25, 0.125):
        candidate = deepcopy(recipe)
        candidate["outer"], *candidate["openings"] = [
            (r + fraction * d).tolist() for r, d in zip(rings, changes, strict=True)
        ]
        try:
            loft19.validate(candidate)
        except ValueError:
            continue
        report.update(
            applied=True,
            step_fraction=fraction,
            max_shift_mm=float(fraction * max(np.linalg.norm(v, axis=-1).max() for v in changes)),
        )
        return candidate, report
    return deepcopy(recipe), report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    for name in ("weights", "recipe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    proposal = json.loads(args.recipe.read_text(), object_pairs_hook=organic16.unique)
    with np.load(args.observations, allow_pickle=False) as arrays:
        recipe, report = correct(load(args.weights), arrays, proposal)
    loft19.export(recipe, args.output, args.native)
    organic16.write(args.output / "correction.json", report)
