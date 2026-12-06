"""Correct a frozen fluted draft from registered observations and a rendered proposal."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage
import torch
from torch import nn

from . import feedback41_data as data, joint30 as j, organic16, organic28, shared40
from .benchmark28 import digest
from .organic16_mesh import check

SCHEMA = "formacad.private.feedback41.v1"
ARMS = ("direct", "feedback")


def planes(image):
    mask = np.asarray(image["mask"])
    depth = np.asarray(image["depth_mm"], float) + np.asarray(image["center_mm"])[:, None, None]
    check(
        mask.shape == depth.shape == (3, 64, 64)
        and mask.dtype == bool
        and mask.any((1, 2)).all()
        and np.isfinite(depth[mask]).all(),
        "invalid cameras",
    )
    return mask, depth


def levels(image):
    mask, z = planes(image)
    values = z[2][mask[2]]
    # Estimate a flat upper cap under moderate depth jitter. The fixture has a
    # known horizontal base at zero. Use the median near the foremost return.
    h = float(np.median(values[values >= values.max() - 0.65]))
    check(h > 0, "expected positive height above registered zero")
    lower = np.sort(values[(values > 0.05 * h) & (values < 0.4 * h)])
    floor = 0.0
    if len(lower) >= 3:
        # Exact plateaus in rendered data take precedence. In noisy observations
        # require a narrow cluster of returns before proposing a floor elevation.
        unique, n = np.unique(lower.round(4), return_counts=True)
        if n.max() >= 3:
            floor = float(unique[n.argmax()])
        else:
            end = np.searchsorted(lower, lower + 0.45)
            i = int((end - np.arange(len(end))).argmax())
            if end[i] - i >= 8:
                floor = float(np.median(lower[i : end[i]]))
    return h, floor


def describe(image):
    m, z = planes(image)
    pitch = float(image["pitch_mm"])
    c = np.asarray(image["center_mm"])
    check(np.isfinite(pitch) and pitch > 0 and c.shape == (3,), "invalid registration")
    h, floor = levels(image)
    out = [h, floor, float(floor > 0)]
    # Width and visible depth along the two side cameras in four vertical bands.
    for axis in (0, 1):
        rows, cols = np.nonzero(m[axis])
        vertical, horizontal = (rows, cols) if axis == 0 else (cols, rows)
        t = np.clip(((vertical - 31.5) * pitch + c[2]) / h, 0, 1)
        side = (horizontal - 31.5) * pitch + c[1 - axis]
        depth = z[axis][m[axis]]
        for i in range(4):
            k = np.minimum(3, (4 * t).astype(int)) == i
            out.extend(
                [side[k].min(), side[k].max(), depth[k].max(), depth[k].mean()]
                if k.any()
                else [0] * 4
            )
    cap = m[2] & (np.abs(z[2] - h) < 0.35)
    gaps = ndimage.binary_fill_holes(cap) & ~cap
    for mask in (cap, gaps):
        row, col = np.nonzero(mask)
        out.append(np.sqrt(len(row)) * pitch)
        for ids, offset in ((col, c[0]), (row, c[1])):
            q = (ids - 31.5) * pitch + offset
            out.extend([q.min(), q.max(), q.mean(), q.std()] if len(q) else [0] * 4)
    return np.asarray(out, np.float32)


def features(draft, obs, image, arm):
    check(arm in ARMS, "unknown correction")
    a = describe(obs)
    # Match input count, optimization and initialization across both experiments.
    b = a - describe(image) if arm == "feedback" else a
    return np.asarray(
        [*j.continuous(draft), draft["channels"], draft["through"], draft["lobes"], *a, *b],
        np.float32,
    )


class Correction(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer("center", torch.zeros(n))
        self.register_buffer("scale", torch.ones(n))
        self.layers = nn.Sequential(
            nn.Linear(n, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, len(j.RANGES))
        )

    def forward(self, x):
        return self.layers(((x - self.center) / self.scale).clamp(-6, 6))


def load(weights, editor_digest):
    obj = torch.load(weights, map_location="cpu", weights_only=True)
    check(
        all(obj.get(k) == v for k, v in data.PRIVATE.items())
        and obj.get("schema") == SCHEMA
        and obj.get("editor") == editor_digest
        and obj.get("arm") in ARMS,
        "wrong editor or restricted checkpoint",
    )
    net = Correction(len(obj["weights"]["center"]))
    net.load_state_dict(obj["weights"])
    check(
        all(torch.isfinite(p).all() for p in net.state_dict().values()) and (net.scale > 0).all(),
        "invalid weights",
    )
    return obj["arm"], net.eval()


@torch.inference_mode()
def correct(model, draft, obs, image):
    arm, net = model
    delta = net(torch.from_numpy(features(draft, obs, image, arm))).numpy()
    p = np.asarray(j.continuous(draft)) + delta
    return j.recipe(j.STATES.index((draft["channels"], draft["through"])), draft["lobes"] - 3, p)


def export(recipe, output):
    from . import multi29_step

    meta, _ = organic28.sample(recipe)
    output.mkdir(mode=0o700)
    report = multi29_step.export(recipe, meta, output / "part.step")
    organic16.write(
        output / "record.json",
        dict(recipe=recipe, mesh=meta, origin="feedback41", review_required=True),
    )
    return report


def floor_review(recipe, obs):
    """Report weak evidence independently of fitting. Never certify hidden geometry."""
    h, plateau = levels(obs)
    z = obs["points_mm"][:, 2]
    normals = obs["normals"]
    candidates = z[(normals[:, 2] > 0.99999) & (z > 0.05 * h) & (z < 0.4 * h)]
    count = recipe["channels"] - recipe["through"]
    predicted = recipe["height_mm"] * recipe["floor_fraction"] if count else None
    return dict(
        blind_channels=count,
        predicted_z_mm=predicted,
        possible_plateau_z_mm=plateau or None,
        upward_samples=len(candidates),
        possible_sample_z_mm=float(np.median(candidates)) if len(candidates) else None,
        inspect_floor_section=bool(count or plateau or len(candidates)),
    )


def run(editor, weights, observations, output, refine=True):
    from . import feedback41_fit as fit, aperture39

    check(not output.exists(), "use a fresh output directory")
    paths = dict(editor=editor, weights=weights, capture=observations)
    before = {k: digest(p) for k, p in paths.items()}
    model = load(weights, before["editor"])
    with np.load(observations, allow_pickle=False) as f:
        obs = {
            k: f[k] for k in ("points_mm", "normals", "mask", "depth_mm", "pitch_mm", "center_mm")
        }
    draft = data.predict(shared40.load(editor), obs)
    image = data.render(draft, obs)
    prediction = correct(model, draft, obs, image)
    recipe, audit = fit.refine(obs, draft, prediction) if refine else (prediction, None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "proposal"
        step = export(recipe, stage)
        views = aperture39.review(observations, stage / "part.step")
        check(before == {k: digest(p) for k, p in paths.items()}, "changed input")
        result = dict(
            **data.PRIVATE,
            inputs=before,
            review_required=True,
            arm=model[0],
            draft=draft,
            prediction=prediction,
            recipe=recipe,
            fit=audit,
            step=step,
            views=views,
            floor_review=floor_review(recipe, obs),
            record=digest(stage / "record.json"),
        )
        organic16.write(stage / "review.json", result)
        stage.rename(output)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("editor", "weights", "observations", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--neural-only", dest="refine", action="store_false")
    print(run(**vars(p.parse_args()))["recipe"])
