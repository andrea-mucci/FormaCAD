"""Operation hints from attributed CAD prose. No hint modifies a proposed design."""

from functools import lru_cache
import hashlib
from pathlib import Path
import re

import torch
from torch import nn
from .hybrid_native import require

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/gen4/human"
WEIGHTS = ROOT / "weights/human4.pt"
QUESTIONS = {
    "hole": "For the opening, what are its diameter, centre coordinates and depth, or should it go through?",
    "extrusion": "Which closed profile should be extruded, in what direction and by how much?",
    "mirror": "Which feature should be reflected, across which axis, and should both copies remain?",
    "fillet": "Which edges should be rounded and what radius should they share?",
    "chamfer": "Which edges need a bevel and what setback should be used?",
    "shell": "Is this a hollow body? Which faces stay open and what is the wall thickness?",
    "loft": "Is a loft intended? Which section profiles and planes should it connect?",
    "revolve": "Should a profile revolve around an axis? Which profile, axis and angle?",
    "sweep": "Should a profile follow a path? Which profile and path are intended?",
}
LABELS = list(QUESTIONS)
SEED = 1804
SIZE = 4096


def grams(text):
    for word in re.findall("[a-z]+", text.lower()):
        if len(word) < 4:
            continue
        padded = "^" + word + "$"
        for n in (3, 4, 5):
            for j in range(len(padded) - n + 1):
                yield padded[j : j + n]


def bucket(piece):
    return int.from_bytes(hashlib.blake2s(piece.encode(), digest_size=4).digest(), "big") % SIZE


def features(text):
    x = torch.zeros(SIZE)
    for g in set(grams(text)):
        x[bucket(g)] = 1
    return nn.functional.normalize(x, dim=0)


def network():
    return nn.Sequential(nn.Linear(SIZE, 32), nn.ReLU(), nn.Linear(32, len(LABELS)))


def fit(rows):
    require(
        rows and all(r["label"] in QUESTIONS for r in rows), "Need labelled operation descriptions"
    )
    torch.manual_seed(SEED)
    net = network()
    x = torch.stack([features(r["text"]) for r in rows])
    y = torch.tensor([LABELS.index(r["label"]) for r in rows])
    opt = torch.optim.AdamW(net.parameters(), lr=0.012)
    for _ in range(80):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(x), y)
        loss.backward()
        opt.step()
    # Retain hashed five-character evidence exclusive to one class in training.
    owners = {}
    for r in rows:
        for g in grams(r["text"]):
            if len(g) == 5:
                owners.setdefault(g, set()).add(r["label"])
    cues = {
        hashlib.sha256(g.encode()).hexdigest(): next(iter(v))
        for g, v in owners.items()
        if len(v) == 1
    }
    return dict(version=1, labels=LABELS, state=net.state_dict(), cues=cues)


class Adviser:
    def __init__(self, checkpoint):
        require(
            checkpoint["version"] == 1 and checkpoint["labels"] == LABELS,
            "Incompatible intent model",
        )
        self.net = network().eval()
        self.net.load_state_dict(checkpoint["state"])
        self.cues = checkpoint["cues"]

    @torch.inference_mode()
    def predict(self, text):
        require(isinstance(text, str) and 0 < len(text) <= 6000, "Supply a short CAD description")
        scores = self.net(features(text)).softmax(0)
        i = int(scores.argmax())
        label = LABELS[i]
        support = sum(
            self.cues.get(hashlib.sha256(g.encode()).hexdigest()) == label
            for g in set(grams(text))
            if len(g) == 5
        )
        return dict(
            label=label, score=float(scores[i]), offer=float(scores[i]) >= 0.55 and support >= 2
        )


@lru_cache(maxsize=4)
def load(path=WEIGHTS):
    return Adviser(torch.load(path, map_location="cpu", weights_only=True))


def suggest(text):
    """Optional follow-up only. The question does not promise kernel support."""
    if not isinstance(text, str) or not text.strip() or len(text) > 6000:
        return None
    p = load().predict(text)
    return QUESTIONS[p["label"]] if p["offer"] else None
