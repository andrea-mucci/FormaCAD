"""Train the spatial set reader from scratch, holding out half the permutations."""

import argparse
from itertools import permutations
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from . import spatial14 as s


def orders(kind, held):
    return list(permutations(s.FIELDS[kind]))[int(held) :: 2]


def training():
    r = random.Random(1414)
    for i in range(2048):
        k = i % 2
        order = r.choice(orders(k, False))
        parts = []
        for role in order:
            name = r.choice(s.LABELS[role])
            value = f"{r.randint(1, 80)} mm"
            parts.append(
                r.choice([f"{name} {value}", f"{value} {name}", f"set the {name} to {value}"])
            )
        if r.random() < 0.5:
            parts[0] = s.KINDS[k] + " " + parts[0]
        yield s.clauses(", ".join(parts)), k, [s.ROLES.index(key) for key in order]


def train(path):
    torch.set_num_threads(1)
    torch.manual_seed(1414)
    rows = list(training())
    vocab = {
        w: i + 1
        for i, w in enumerate(
            sorted({w for row, _, _ in rows for part in row for w in part["tokens"]})
        )
    }
    x = torch.stack([s.encode(row, vocab) for row, _, _ in rows])
    y = torch.tensor([k for _, k, _ in rows])
    z = torch.tensor([labels + [-100] * (5 - len(labels)) for _, _, labels in rows])
    model = s.Reader(len(vocab) + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(12):
        for idx in torch.randperm(len(x)).split(64):
            kind, role = model(x[idx])
            loss = F.cross_entropy(kind, y[idx]) + F.cross_entropy(role.transpose(1, 2), z[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(dict(model=model.state_dict(), vocab=vocab), f)
    print(sum(p.numel() for p in model.parameters()), "parameters")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    train(p.parse_args().output)
