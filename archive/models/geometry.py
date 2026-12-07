"""Predict editable upright lofts from registered points and/or signed depth views."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch
from torch import nn

import formacad.models.edit_generator as edit_generator_module
import formacad.kernel.loft as loft_module
from formacad.data.geometry_examples import KINDS
from formacad.data.sources import write
from formacad.data.mesh_io import check

SCHEMA = "formacad.geometry21.v1"
SIZES = {"small": (64, 2), "large": (176, 4)}
WIDTH = 54


def frame(arrays, modes):
    modes = tuple(modes)
    check(
        modes and len(set(modes)) == len(modes) and set(modes) <= {"points", "views"},
        "invalid modalities",
    )
    clouds = {k: edit_generator_module.xyz(arrays, k) for k in modes}
    p = np.concatenate(list(clouds.values()))
    lo, hi = p.min(0), p.max(0)
    check(min(hi - lo) > 0.02 and max(hi - lo) < 9999, "unsupported extent")
    origin = (lo + hi) / 2
    origin[2] = lo[2]
    scale = max(hi[:2] - lo[:2]) / 2
    height = hi[2] - lo[2]
    clouds = {k: (q - origin) / [scale, scale, height] for k, q in clouds.items()}
    return clouds, dict(origin=origin.tolist(), scale=float(scale), height=float(height))


def floor_evidence(p):
    z, n = np.unique(np.round(p[:, 2], 5), return_counts=True)
    valid = (z > 0.001) & (z < 0.85)
    if not valid.any():
        return 0.0, 0.0
    i = np.argmax(n * valid)
    return float(z[i]), float(n[i] / len(p))


def image_evidence(arrays):
    d, m = arrays["depth_mm"][2], arrays["mask"][2]
    filled = ndimage.binary_fill_holes(m)
    high = m & (d >= np.max(d[m]) - 0.002 * np.ptp(d[m]))

    def count(mask):
        labels, n = ndimage.label(mask)
        areas = np.bincount(labels.ravel())[1:]
        return min(3, np.sum(areas > 4))

    return [
        count(filled & ~m),
        count(ndimage.binary_fill_holes(high) & ~high),
        high.sum() / filled.sum(),
        (filled & ~m).sum() / filled.sum(),
    ]


def observe(arrays, modalities=("points", "views")):
    clouds, f = frame(arrays, modalities)
    features = np.zeros((2, 5, WIDTH), np.float32)
    mask = np.zeros(2, bool)
    for i, k in enumerate(("points", "views")):
        if k not in clouds:
            continue
        mask[i] = True
        p = clouds[k]
        r = np.linalg.norm(p[:, :2], axis=1)
        z = p[:, 2]
        center = z[r < 0.18]
        features[i, :, :40] = edit_generator_module.channels(p)
        features[i, :, 40:] = [
            *floor_evidence(p),
            np.mean(z < 0.001),
            np.mean(z > 0.999),
            np.mean(r < 0.18),
            np.max(center, initial=0),
            *np.quantile(r, [0.1, 0.3, 0.6, 0.9]),
            *(image_evidence(arrays) if k == "views" else [0] * 4),
        ]
    return features, mask, f


class Model(nn.Module):
    def __init__(self, size="small"):
        super().__init__()
        w, layers = SIZES[size]
        self.size = size
        self.project = nn.Linear(WIDTH, w)
        self.position = nn.Parameter(torch.randn(1, 10, w) * 0.04)
        self.cls = nn.Parameter(torch.zeros(1, 1, w))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                w, 4, 2 * w, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            ),
            layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(w)
        self.op = nn.Linear(w, len(KINDS))
        self.sizes = nn.Linear(w, 2)
        self.outline = nn.Linear(w, edit_generator_module.N)

    def forward(self, x, present):
        b = len(x)
        valid = present.repeat_interleave(5, dim=1)
        x = torch.where(present[:, :, None, None], x, 0.0)
        tokens = self.project(x.flatten(1, 2)) + self.position
        pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
        y = self.norm(
            self.encoder(
                torch.cat((self.cls.expand(b, -1, -1), tokens), 1), src_key_padding_mask=pad
            )
        )
        weights = present[:, :, None, None] / present.sum(1).clamp_min(1)[:, None, None, None]
        rings = (weights * y[:, 1:].reshape(b, 2, 5, -1)).sum(1)
        anchor = (weights * x[:, :, :, : edit_generator_module.N]).sum(1)
        outline = (anchor + 0.4 * self.outline(rings).tanh()).clamp(0.1, 1.6)
        return self.op(y[:, 0]), self.sizes(y[:, 0]).sigmoid(), outline


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA and state.get("kinds") == KINDS, "incompatible checkpoint")
    model = Model(state["size"])
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def generate(model, arrays, modalities=("points", "views"), refine=True):
    from formacad.solvers.geometry_decode import decode

    x, m, f = observe(arrays, modalities)
    logits, sizes, outline = model(torch.from_numpy(x[None]), torch.from_numpy(m[None]))
    scores = logits.softmax(-1)[0].tolist()
    kind = KINDS[int(logits.argmax())]
    ratio, floor = sizes[0].tolist()
    clouds, _ = frame(arrays, modalities)
    normals = arrays.get("normals") if "points" in modalities else None
    recipe, report = decode(
        clouds, f, normals, kind, outline[0].numpy(), ratio, floor * 0.2, refine
    )
    loft_module.validate(recipe)
    report.update(
        operation=kind,
        modalities=list(modalities),
        model_size=model.size,
        uncalibrated_scores=dict(zip(KINDS, scores, strict=True)),
        predicted_scale=ratio,
        predicted_floor_fraction=floor * 0.2,
        review_required=True,
        scope="Approximate upright radial loft. Check topology, origin, floor and walls. Scores are uncalibrated.",
    )
    return recipe, report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--modalities", nargs="+", choices=["points", "views"], default=["points", "views"]
    )
    p.add_argument("--network-only", action="store_true")
    p.add_argument("--native", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    with np.load(a.input, allow_pickle=False) as arrays:
        r, report = generate(load(a.weights), arrays, a.modalities, not a.network_only)
    loft_module.export(r, a.output, a.native)
    write(a.output / "prediction.json", report)
    print(json.dumps(report, indent=2))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"old": "edit_generator_module", "loft19": "loft_module"}
)
