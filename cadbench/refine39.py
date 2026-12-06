"""Budgeted 64³ material reconstruction from registered oriented points and optional depth."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn

from . import field26, field27, field37, fusion38, fusion38_data, organic16 as o
from .organic16_mesh import check

SCHEMA = "formacad.private.refine39.v1"
CAP = 8192
Q = field26.grid(64).reshape(-1, 3)
WIDTH = 42


class Head(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(WIDTH, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2)
        )

    def forward(self, x):
        y = super().forward(x)
        # Residual on the interpolated log odds. Second output predicts boundary membership.
        return y[:, 0] + x[:, 0], y[:, 1]


def select(prob, points, cap=CAP):
    """Prioritize uncertain or changing parents and directly observed patches."""
    check(
        prob.shape == (32,) * 3 and np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all(),
        "invalid coarse probabilities",
    )
    check(type(cap) is int and 0 <= cap <= 32768, "invalid refinement budget")
    hits = np.zeros_like(prob, dtype=bool)
    ijk = np.floor(np.clip(points[:, [2, 0, 1]], 0, 1) * 32).astype(int).clip(0, 31)
    hits[tuple(ijk.T)] = True
    jump = ndi.maximum_filter(prob, 3) - ndi.minimum_filter(prob, 3)
    uncertainty = 4 * prob * (1 - prob)
    candidate = hits | (jump > 0.25) | (uncertainty > 0.2)
    priority = uncertainty + 0.65 * jump + 0.8 * hits
    ids = np.flatnonzero(candidate)
    chosen = ids[np.argsort(-priority.flat[ids], kind="stable")[:cap]]
    parent = np.stack(np.unravel_index(chosen, prob.shape), axis=1)
    children = 2 * parent[:, None, :] + np.indices((2,) * 3).reshape(3, -1).T
    return np.ravel_multi_index(children.reshape(-1, 3).T, (64,) * 3)


def interpolate(prob):
    return ndi.zoom(prob, 2, order=1, mode="nearest", grid_mode=True)


@torch.inference_mode()
def coarse(model, obs):
    keep = np.asarray([c is not None for c in obs[2]])
    x = fusion38_data.inputs(*fusion38_data.encode(*obs), keep)
    return model(torch.from_numpy(x)[None]).sigmoid()[0].numpy()


@torch.inference_mode()
def features(model, obs, linear, ids):
    if not len(ids):
        return np.empty((0, WIDTH), dtype=np.float32)
    p = linear.ravel()[ids].clip(0.0025, 0.9975)
    q = Q[ids]
    context = np.column_stack(
        (
            np.log(p / (1 - p)),
            ndi.minimum_filter(linear, 3).ravel()[ids],
            ndi.maximum_filter(linear, 3).ravel()[ids],
            np.minimum(q, 1 - q).min(1) * 32,
        )
    )
    blocks = []
    for start in range(0, len(ids), field27.CHUNK):
        x = field37.evidence(*obs, q[start : start + field27.CHUNK])
        prior = model.prior(torch.from_numpy(x)).numpy()
        blocks.append(np.column_stack((prior, x)))
    return np.column_stack((context, np.concatenate(blocks))).clip(-6, 6).astype(np.float32)


def apply(head, linear, ids, x):
    result = linear.copy()
    with torch.inference_mode():
        result.ravel()[ids] = head(torch.from_numpy(x))[0].sigmoid().numpy()
    check(np.isfinite(result).all(), "nonfinite reconstruction")
    return result


def predict(model, head, obs, cap=CAP):
    base = coarse(model, obs)
    linear = interpolate(base)
    ids = select(base, obs[0], cap)
    if not len(ids):
        return linear
    return apply(head, linear, ids, features(model, obs, linear, ids))


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(
        state.get("schema") == SCHEMA
        and state.get("private") is True
        and state.get("weight_release") == state.get("redistribution") == "deny",
        "invalid private checkpoint",
    )
    model, head = fusion38.Fusion(), Head()
    model.load_state_dict(state["parent"])
    head.load_state_dict(state["model"])
    return model.eval(), head.eval()


def archive(output, prob, center, span, available, digest):
    center, span = np.asarray(center, float), np.asarray(span, float)
    check(
        center.shape == span.shape == (3,)
        and np.isfinite([center, span]).all()
        and (span > 0).all(),
        "invalid registration",
    )
    check(
        prob.shape in ((32,) * 3, (64,) * 3)
        and np.isfinite(prob).all()
        and ((prob >= 0) & (prob <= 1)).all(),
        "invalid probabilities",
    )
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            probability_zxy=prob,
            center_mm=center,
            span_mm=span,
            available_xyz=np.asarray(available, bool),
            weights_sha256=digest,
            advisory_only=True,
        )


def export(weights, observations, output, cap=CAP):
    model, head = load(weights)
    with np.load(observations, allow_pickle=False) as f:
        required = {"points", "normals", "center_mm", "span_mm"}
        check(
            required <= set(f.files) <= required | {"depth_" + a for a in "xyz"}
            and len(set(f.files)) == len(f.files),
            "invalid observations",
        )
        cameras = [f.get("depth_" + a) for a in "xyz"]
        pred = predict(model, head, (f["points"], f["normals"], cameras), cap)
        archive(
            output,
            pred,
            f["center_mm"],
            f["span_mm"],
            [a is not None for a in cameras],
            o.digest(weights.read_bytes()),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "observations", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cap", type=int, default=CAP)
    os.umask(0o077)
    torch.set_num_threads(1)
    export(**vars(parser.parse_args()))
