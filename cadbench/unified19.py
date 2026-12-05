"""Shared masked transformer for local text, point and depth retrieval."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .learn18_geometry import describe, surfaces
from .organic16_mesh import check

MODALITIES = ("points", "views", "text")
WORDS = [
    [("elongated", "long"), ("oval", "oblong"), ("balanced", "equal")],
    [("flat", "thin"), ("moderate", "medium"), ("thick", "deep")],
    [("uniform", "even"), ("varied", "mixed"), ("uneven", "irregular")],
    [("short", "compact"), ("noticeable", "distinct"), ("extended", "projecting")],
]
VOCAB = {w: i + 1 for i, w in enumerate(w for group in WORDS for pair in group for w in pair)}
SLOTS = {w: (i, j) for i, group in enumerate(WORDS) for j, pair in enumerate(group) for w in pair}
SCHEMA = "formacad.private.unified19.v1"
# Each token is one geometric statistic family. Pad the three principal spreads to seven.
GROUPS = [
    [0, 1, 2, -1, -1, -1, -1],
    list(range(3, 10)),
    list(range(10, 17)),
    *[list(range(i, 38, 3)) for i in range(17, 20)],
    *[list(range(i, 52, 2)) for i in range(38, 40)],
]


def attributes(stats):
    s = np.asarray(stats)
    check(
        s.shape == (52,) and np.isfinite(s).all() and min(s[:3]) > 0 and s[8] > 0,
        "invalid shape statistics",
    )
    values = (s[1] / s[2], s[0] / s[1], s[8] - s[4], s[9] / s[8])
    return tuple(
        int(np.searchsorted(edges, x))
        for edges, x in zip(((0.55, 0.82), (0.40, 0.73), (0.55, 0.91), (1.07, 1.17)), values)
    )


def caption(stats, variant=2):
    """Synthetic shape description. No names, dimensions, source text or instance IDs."""
    check(variant in (0, 1, 2, 3), "unknown caption variant")
    choices = ((0, 0, 0, 0), (1, 1, 1, 1), (1, 0, 1, 0), (0, 1, 0, 1))[variant]
    a, b, c, d = (WORDS[i][level][choices[i]] for i, level in enumerate(attributes(stats)))
    if variant == 0:
        return f"a {a} shape with {b} thickness, {c} radii and a {d} outer tail"
    if variant == 1:
        return f"make the radii {c}, the shape {a} and {b}, and the outer tail {d}"
    if variant == 2:
        return f"look for a {b} and {a} form with a {d} outer tail and {c} radii"
    return f"an object with {d} outer tail, {c} radii and {a}, {b} proportions"


def tokens(text):
    check(isinstance(text, str) and len(text) <= 4096, "supply a short text query")
    words = re.findall("[a-z]+", text.lower())
    check(
        not set(words) & {"no", "not", "never", "without", "avoid", "except"},
        "negated queries unsupported",
    )
    seen = {}
    for w in words:
        if w in SLOTS:
            i, j = SLOTS[w]
            check(i not in seen or SLOTS[seen[i]][1] == j, "conflicting shape words")
            seen.setdefault(i, w)
    check(seen, "no supported shape words")
    return [VOCAB[w] for w in seen.values()] + [0] * (4 - len(seen))


class Unified(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab = VOCAB.copy()
        self.register_buffer("center", torch.zeros(52))
        self.register_buffer("scale", torch.ones(52))
        self.register_buffer("groups", torch.tensor(GROUPS), persistent=False)
        self.scalar = nn.Linear(7, 48)
        self.word = nn.Embedding(len(VOCAB) + 1, 48, padding_idx=0)
        self.kind = nn.Parameter(torch.randn(3, 48) * 0.05)
        self.stat = nn.Parameter(torch.randn(8, 48) * 0.1)
        self.position = nn.Parameter(torch.randn(4, 48) * 0.03)
        self.cls = nn.Parameter(torch.randn(1, 1, 48) * 0.1)
        self.attention = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                48, 4, 96, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            ),
            num_layers=2,
            norm=nn.LayerNorm(48),
            enable_nested_tensor=False,
        )
        self.read = nn.Linear(48, 52)
        self.correct = nn.Linear(48, 52)

    def forward(self, stats, words, mask):
        """Visible modalities in points, views, text order. Dropped values have no influence."""
        active = mask[:, :2]
        stats = torch.where(active[:, :, None], stats, self.center)
        words = torch.where(mask[:, 2, None], words, 0)
        z = F.pad(((stats - self.center) / self.scale).clamp(-4, 4), (0, 1))
        geom = self.scalar(z[:, :, self.groups]) + self.stat + self.kind[:2, None, :]
        lang = self.word(words) + self.position + self.kind[2]
        valid = torch.cat(
            [torch.ones_like(mask[:, :1]), active.repeat_interleave(8, dim=1), words != 0], dim=1
        )
        x = torch.cat((self.cls.expand(len(stats), -1, -1), geom.flatten(1, 2), lang), dim=1)
        h = self.attention(x, src_key_padding_mask=~valid)[:, 0]
        count = active.sum(1, keepdim=True)
        anchor = (stats - self.center).sum(1) / count.clamp_min(1)
        value = torch.where(
            count > 0, anchor + 0.045 * self.correct(h).tanh(), self.scale * self.read(h)
        )
        # A fixed extra coordinate retains distance from the training center after normalization.
        return F.normalize(F.pad(value, (0, 1), value=2.0), dim=-1)


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    check(state.get("schema") == SCHEMA and state.get("vocab") == VOCAB, "incompatible checkpoint")
    model = Unified()
    model.load_state_dict(state["model"])
    return model.eval()


def visibility(modalities):
    selected = set(modalities)
    check(bool(selected) and selected <= set(MODALITIES), "choose points, views and/or text")
    return torch.tensor([m in selected for m in MODALITIES])


@torch.inference_mode()
def encode(model, arrays=None, text=None, modalities=("points", "views")):
    visible = visibility(modalities)
    check(visible[2] or text is None, "include text in modalities to use a description")
    words = tokens(text) if visible[2] else [0] * 4
    stats = torch.zeros(2, 52)
    if visible[:2].any():
        check(arrays is not None, "geometry requires trusted local arrays")
    if visible[0]:
        points = np.asarray(arrays["points_mm"], dtype=float)
        check(
            points.ndim == 2
            and points.shape[1] == 3
            and 16 <= len(points) <= 65536
            and np.isfinite(points).all(),
            "invalid point cloud",
        )
        # Match the original float32 normalization when Gen-16 frame metadata is available.
        if "center_mm" in arrays and "pitch_mm" in arrays:
            center = np.asarray(arrays["center_mm"], dtype=float)
            pitch = float(arrays["pitch_mm"])
            check(
                center.shape == (3,)
                and np.isfinite(center).all()
                and np.isfinite(pitch)
                and pitch > 0,
                "invalid frame",
            )
            points = ((points - center) / (31 * pitch)).astype("f4")
        stats[0] = torch.from_numpy(describe(points))
    if visible[1]:
        mask = np.asarray(arrays["mask"])
        depth = np.asarray(arrays["depth_mm"], dtype=float)
        pitch = float(arrays["pitch_mm"])
        check(
            mask.shape == depth.shape == (3, 64, 64)
            and mask.dtype == np.bool_
            and mask.any(axis=(1, 2)).all()
            and np.isfinite(depth).all()
            and np.isfinite(pitch)
            and pitch > 0,
            "invalid depth maps",
        )
        visible_depth = np.where(mask, depth / (31 * pitch), 0.0)
        check(np.max(np.abs(visible_depth)) <= 1.01, "inconsistent depth frame")
        images = np.concatenate((visible_depth, mask)).astype("f4")
        stats[1] = torch.from_numpy(describe(surfaces(images)[1]))
    return model(stats[None], torch.tensor([words]), visible[None])[0]


def rank(model, query, text, modalities, gallery, target):
    def read(path, description, modes):
        if path is None:
            return encode(model, None, description, modes)
        with np.load(path, allow_pickle=False) as arrays:
            return encode(model, arrays, description, modes)

    vector = read(query, text, modalities)
    targets = {"points": ("points",), "views": ("views",), "both": ("points", "views")}[target]
    rows = [dict(file=str(p), cosine=float(vector @ read(p, None, targets))) for p in gallery]
    return sorted(rows, key=lambda row: -row["cosine"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--query", type=Path)
    parser.add_argument("--text")
    parser.add_argument("--modalities", choices=MODALITIES, nargs="+", required=True)
    parser.add_argument("--gallery", type=Path, nargs="+", required=True)
    parser.add_argument("--target", choices=("points", "views", "both"), default="views")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(
        json.dumps(
            rank(
                load(args.weights),
                args.query,
                args.text,
                args.modalities,
                args.gallery,
                args.target,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
