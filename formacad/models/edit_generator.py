"""Generate an editable upright section loft from geometric observations and optional edit words."""

import argparse
import json
import os
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn

from formacad.data.mesh_io import check
from formacad.data.sources import write

SCHEMA = "formacad.generator20.v1"
LEVELS = np.array([0.0, 0.12, 0.36, 0.68, 1.0])
N = 12
ANGLES = np.arange(N) * (2 * np.pi / N)
RAYS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], 1)
KINDS = ("solid", "cavity", "through")
# Closed language. A word's learned embedding supplies intent to the network.
PHRASES = (
    ("make solid", "fill the opening", "make the opening solid"),
    ("add a cavity", "make a cup", "add a cup"),
    ("cut through", "make a tube", "cut the opening through"),
)
VOCAB = {
    w: i + 1
    for i, w in enumerate(sorted(set(" ".join(sum((list(g) for g in PHRASES), [])).split())))
}
ALLOWED = {"", *sum((list(g) for g in PHRASES), [])}


def words(text):
    s = " ".join(re.sub(r"[.!]+$", "", text.strip().lower()).split())
    check(s in ALLOWED, "unsupported or conflicting edit. Choose one documented phrase")
    ids = [VOCAB[w] for w in s.split()]
    return ids + [0] * (5 - len(ids))


def xyz(arrays, mode):
    if mode == "points":
        p = np.asarray(arrays["points_mm"], dtype=float)
        check(p.ndim == 2 and p.shape[1] == 3 and 16 <= len(p) <= 65536, "invalid points")
    else:
        check(mode == "views", "invalid modality")
        d, m = np.asarray(arrays["depth_mm"]), np.asarray(arrays["mask"])
        pitch = np.asarray(arrays["pitch_mm"])
        center = np.asarray(arrays.get("center_mm", np.zeros(3)), dtype=float)
        check(
            d.shape == m.shape == (3, 64, 64)
            and m.dtype == bool
            and m.any((1, 2)).all()
            and pitch.shape == ()
            and 0 < float(pitch) < 1e4
            and center.shape == (3,),
            "invalid orthographic views",
        )
        clouds = []
        for i, (depth, mask) in enumerate(zip(d, m, strict=True)):
            y, x = np.nonzero(mask)
            q = np.stack([(x - 31.5) * pitch, (y - 31.5) * pitch, depth[mask]], 1)
            clouds.append(np.roll(q, i + 1, axis=1))
        p = np.concatenate(clouds) + center
    check(np.isfinite(p).all() and np.abs(p).max() < 1e6, "invalid geometry")
    return p


def channels(q):
    # Aggregate angular envelopes separately at each height. Preserve inner samples
    # and cap occupancy so the network can distinguish cups, solids and tubes.
    r = np.linalg.norm(q[:, :2], axis=1)
    a = np.rint(np.arctan2(q[:, 1], q[:, 0]) * N / (2 * np.pi)).astype(int) % N
    z = q[:, 2]
    rows = []
    for t, w in zip(LEVELS, [0.08, 0.09, 0.14, 0.17, 0.11], strict=True):
        sel = np.abs(z - t) < w
        outer = np.zeros(N)
        np.maximum.at(outer, a[sel], r[sel])
        support = (q[sel, :2] @ RAYS.T).max(0, initial=0)
        inner = np.full(N, 2.0)
        np.minimum.at(inner, a[sel], r[sel])
        fallback = np.where(outer > 0, outer, support)
        rows.append(
            np.r_[
                fallback,
                inner,
                support,
                np.mean(sel),
                np.mean(sel & (r < 0.18)),
                np.mean(sel & (r < 0.4)),
                np.mean((abs(z - t) < 0.018) & (r < 0.25)),
            ]
        )
    return np.array(rows, dtype=np.float32)


def observe(arrays, modalities=("points", "views")):
    modes = tuple(modalities)
    check(
        modes and len(set(modes)) == len(modes) and set(modes) <= {"points", "views"},
        "choose points and/or views",
    )
    clouds = {k: xyz(arrays, k) for k in modes}
    p = np.concatenate(list(clouds.values()))
    lo, hi = p.min(0), p.max(0)
    origin = (lo + hi) / 2
    origin[2] = lo[2]
    scale = float(max(hi[:2] - lo[:2]) / 2)
    height = float(hi[2] - lo[2])
    check(min(hi - lo) > 0.02 and max(hi - lo) < 9999, "unsupported extent")
    x = np.zeros((2, len(LEVELS), 40), dtype=np.float32)
    present = []
    for i, k in enumerate(("points", "views")):
        present.append(k in clouds)
        if k in clouds:
            x[i] = channels((clouds[k] - origin) / [scale, scale, height])
    return x, present, dict(origin=origin.tolist(), scale=scale, height=height)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(40, 64)
        self.word = nn.Embedding(len(VOCAB) + 1, 64, padding_idx=0)
        self.kind = nn.Parameter(torch.randn(2, 1, 64) * 0.03)
        self.level = nn.Parameter(torch.randn(5, 64) * 0.03)
        self.cls = nn.Parameter(torch.zeros(1, 1, 64))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            ),
            2,
            enable_nested_tensor=False,
        )
        self.operation = nn.Linear(64, 3)
        self.ratio = nn.Linear(64, 1)
        self.radius = nn.Linear(64, N)

    def forward(self, x, present, tokens):
        b = len(x)
        mask = present[:, :, None, None]
        x = torch.where(mask, x, 0.0)
        h = self.project(x) + self.kind + self.level
        valid = torch.cat(
            [torch.ones_like(present[:, :1]), present.repeat_interleave(5, 1), tokens != 0], 1
        )
        seq = torch.cat([self.cls.expand(b, -1, -1), h.flatten(1, 2), self.word(tokens)], 1)
        y = self.encoder(seq, src_key_padding_mask=~valid)
        weights = mask / present.sum(1)[:, None, None, None].clamp_min(1)
        rings = (y[:, 1:11].reshape(b, 2, 5, 64) * weights).sum(1)
        anchor = (x[:, :, :, :N] * weights).sum(1)
        radii = (anchor + 0.3 * self.radius(rings).tanh()).clamp(0.12, 1.6)
        return self.operation(y[:, 0]), radii, 0.35 + 0.59 * self.ratio(y[:, 0]).sigmoid().flatten()


def recipe(frame, kind, radii, ratio):
    from formacad.kernel.loft import validate

    check(kind in KINDS and 0 < ratio < 1, "invalid operation")
    outer = np.asarray(radii)[:, :, None] * RAYS * frame["scale"]
    floor = int(kind == "cavity")
    result = dict(
        schema="formacad.loft19.v1",
        levels=LEVELS.tolist(),
        height_mm=frame["height"],
        floor_index=floor,
        outer=outer.tolist(),
        openings=[] if kind == "solid" else [(outer[floor:] * ratio).tolist()],
        source=dict(local_order=[0, 1, 2], origin_in_permuted_mm=frame["origin"]),
    )
    validate(result)
    return result


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA and state.get("vocab") == VOCAB, "incompatible checkpoint")
    model = Generator()
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def generate(model, arrays, text="", modalities=("points", "views")):
    x, mask, frame = observe(arrays, modalities)
    logits, radii, ratio = model(
        torch.from_numpy(x[None]), torch.tensor([mask]), torch.tensor([words(text)])
    )
    kind = KINDS[int(logits.argmax())]
    r = recipe(frame, kind, radii[0].numpy(), float(ratio[0]))
    report = dict(
        operation=kind,
        modalities=list(modalities),
        edit=text,
        uncalibrated_scores=dict(zip(KINDS, logits.softmax(1)[0].tolist(), strict=True)),
        review_required=True,
        scope="Approximate upright single-axis shape. Fixed section levels and a single optional centered opening. Verify intent, wall thickness, scale and fit.",
    )
    return r, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--text", default="")
    p.add_argument(
        "--modalities", nargs="+", choices=["points", "views"], default=["points", "views"]
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--native", action="store_true")
    args = p.parse_args()
    from formacad.kernel.loft import export

    os.umask(0o077)
    torch.set_num_threads(1)
    with np.load(args.input, allow_pickle=False) as arrays:
        r, report = generate(load(args.weights), arrays, args.text, args.modalities)
    export(r, args.output, args.native)
    write(args.output / "prediction.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
