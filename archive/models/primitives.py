"""Language and surface retrieval for locally validated Gen-16 arrays."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from formacad.data.primitive_shapes import ALIASES

DEFAULT = Path(__file__).resolve().parents[2] / "weights/multi17.pt"
VOCAB = {word: i for i, word in enumerate(sorted([*ALIASES, *ALIASES.values()]))}
MODALITIES = ("points", "views", "fused")


def features(arrays):
    """Normalize the physical frame consistently across modalities."""
    points, normals, depth, center, pitch = (
        np.asarray(arrays[key], dtype=np.float64)
        for key in ("points_mm", "normals", "depth_mm", "center_mm", "pitch_mm")
    )
    mask = np.asarray(arrays["mask"])
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not 16 <= len(points) <= 65536
        or normals.shape != points.shape
        or center.shape != (3,)
        or pitch.shape != ()
        or pitch <= 0
        or depth.shape != (3, 64, 64)
        or mask.shape != depth.shape
        or mask.dtype != np.bool_
        or not mask.any(axis=(1, 2)).all()
        or not all(np.isfinite(x).all() for x in (points, normals, depth, center, pitch))
        or not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=0.001)
    ):
        raise ValueError("Invalid Gen-16 point, normal, depth, mask or scale arrays")
    scale = pitch * 31.0
    xyz = (points - center) / scale
    visible = np.where(mask, depth / scale, 0.0)
    if np.max(np.abs(xyz)) > 1.01 or np.max(np.abs(visible)) > 1.01:
        raise ValueError("Inconsistent Gen-16 frame")
    cloud = np.concatenate((xyz, normals), axis=1)
    views = np.concatenate((visible, mask))
    return torch.from_numpy(cloud).float(), torch.from_numpy(views).float()


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab = VOCAB.copy()
        self.text = nn.Sequential(nn.Linear(len(self.vocab), 48), nn.ReLU(), nn.Linear(48, 32))
        self.point = nn.Sequential(nn.Linear(6, 32), nn.ReLU(), nn.Linear(32, 48), nn.ReLU())
        self.readout = nn.Sequential(nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 32))
        self.view = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(6, 12, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(512, 32),
        )

    def tokens(self, texts):
        rows = torch.zeros(len(texts), len(self.vocab))
        for row, text in zip(rows, texts):
            for token in re.findall("[a-z]+", text.lower()):
                if token in self.vocab:
                    row[self.vocab[token]] = 1.0
            if not row.any():
                raise ValueError("No supported shape attributes in query")
        return rows

    def geometry(self, cloud, views):
        signal = self.point(cloud)
        points = functional.normalize(
            self.readout(torch.cat((signal.mean(1), signal.amax(1)), dim=1))
        )
        images = functional.normalize(self.view(views))
        return dict(points=points, views=images, fused=functional.normalize(points + images))

    @torch.inference_mode()
    def encode_text(self, texts):
        return functional.normalize(self.text(self.tokens(texts)))

    @torch.inference_mode()
    def encode_geometry(self, files, modality="fused"):
        if modality not in MODALITIES or not files:
            raise ValueError("Supply at least one geometry file and a known modality")
        vectors = []
        for path in files:
            with np.load(path, allow_pickle=False) as data:
                cloud, views = features(data)
            vectors.append(self.geometry(cloud[None], views[None])[modality])
        return torch.cat(vectors)


def load(path=None):
    state = torch.load(path or DEFAULT, map_location="cpu", weights_only=True)
    if state.get("schema") != "formacad.multi17.v1" or state.get("vocab") != VOCAB:
        raise ValueError("Incompatible retrieval checkpoint")
    model = Encoder()
    model.load_state_dict(state["model"])
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    rank = sub.add_parser("rank", help="Rank trusted local Gen-16 geometry arrays")
    rank.add_argument("--text", required=True)
    rank.add_argument("--files", type=Path, nargs="+", required=True)
    rank.add_argument("--weights", type=Path)
    rank.add_argument("--modality", choices=MODALITIES, default="fused")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load(args.weights)
    scores = model.encode_geometry(args.files, args.modality) @ model.encode_text([args.text])[0]
    print(
        json.dumps(
            [
                dict(file=str(args.files[i]), cosine=float(scores[i]))
                for i in scores.argsort(descending=True, stable=True).tolist()
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"F": "functional"})
