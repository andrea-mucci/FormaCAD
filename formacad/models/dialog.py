"""Small byte transformer for experimental two-turn, signed dimension suggestions."""

import math

import torch
from torch import nn
from formacad.models.checkpoint import restore

LABELS = ("ask", "width+", "width-", "height+", "height-", "diameter+", "diameter-")
SCHEMA = "formacad.dialog.byte.v1"
CUTOFF = 0.90


def encode(turns, *, history=True):
    if (
        not isinstance(turns, (list, tuple))
        or len(turns) != 2
        or any(not isinstance(t, str) or not t.strip() or len(t.encode()) > 512 for t in turns)
    ):
        raise ValueError("expected two nonempty turns of at most 512 bytes each")
    # Zero pads. 257 and 258 mark the turns, even for text containing control bytes.
    result = []
    for i in [0, 1] if history else [1]:
        result.append(257 + i)
        result.extend(b + 1 for b in turns[i].encode())
    return torch.tensor(result)


def batch(rows, history):
    return nn.utils.rnn.pad_sequence([encode(t, history=history) for t in rows], batch_first=True)


class Dialog(nn.Module):
    def __init__(self):
        super().__init__()
        self.byte = nn.Embedding(259, 24, padding_idx=0)
        self.turn = nn.Embedding(2, 24)
        self.local = nn.Sequential(nn.Conv1d(24, 48, 5, padding=2), nn.GELU())
        self.summary = nn.Parameter(torch.randn(1, 1, 48) * 0.1)
        self.position = nn.Parameter(torch.randn(1, 343, 48) * 0.05)
        layer = nn.TransformerEncoderLayer(
            48, 4, 96, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.context = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, len(LABELS)))

    def forward(self, tokens):
        valid = tokens != 0
        turns = (tokens == 258).long().cumsum(1)
        raw = self.byte(tokens) + self.turn(turns) * valid.unsqueeze(-1)
        features = self.local(raw.transpose(1, 2)).transpose(1, 2)
        # Pool only real bytes, including the last partial window.
        features = features.masked_fill(~valid.unsqueeze(-1), -1e6)
        pooled = nn.functional.max_pool1d(features.transpose(1, 2), 3, ceil_mode=True)
        sequence = torch.cat((self.summary.expand(len(tokens), -1, -1), pooled.transpose(1, 2)), 1)
        mask = nn.functional.pad(~valid[:, ::3], (1, 0), value=False)
        sequence = sequence.masked_fill(mask.unsqueeze(-1), 0)
        encoded = self.context(
            sequence + self.position[:, : sequence.size(1)], src_key_padding_mask=mask
        )
        return self.out(encoded[:, 0])


def fit(rows, path, seed, history):
    torch.manual_seed(seed)
    model = Dialog()
    inputs = batch([r["turns"] for r in rows], history)
    targets = torch.tensor([LABELS.index(r["label"]) for r in rows])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(24):
        for ids in torch.randperm(len(rows)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(inputs[ids]), targets[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    with path.open("xb") as stream:
        torch.save(
            dict(
                schema=SCHEMA, labels=LABELS, history=history, seed=seed, weights=model.state_dict()
            ),
            stream,
        )


def load(path, history=True, **metadata):
    return restore(path, Dialog, schema=SCHEMA, labels=LABELS, history=history, **metadata)[0]


@torch.inference_mode()
def classify(model, turns, history=True):
    probabilities = model(batch(turns, history)).softmax(-1)
    values, indices = probabilities.max(-1)
    if not all(map(math.isfinite, values.tolist())):
        raise ValueError("invalid prediction")
    return [(LABELS[i], score) for i, score in zip(indices.tolist(), values.tolist(), strict=True)]


def predict(checkpoint, turns):
    return (*classify(load(checkpoint), [turns])[0], CUTOFF)
