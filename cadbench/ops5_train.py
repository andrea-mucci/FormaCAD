"""Train the advanced CAD operation decoder from scratch."""

import argparse
import hashlib
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from . import ops5 as o, ops5_data as data


def train(path, initial=False):
    torch.manual_seed(503)
    torch.set_num_threads(2)
    rows = list(data.training(initial=initial))
    vocab = {
        w: i
        for i, w in enumerate(
            ["<pad>", "<query>", *sorted({w for row in rows for w in row["words"]})]
        )
    }
    n = 1 + max(len(row["words"]) for row in rows)
    x = torch.zeros(len(rows), n, dtype=torch.long)
    tags = torch.full((len(rows), n - 1), -100)
    y = torch.tensor([[o.OPS.index(row["operation"]), o.EDGES.index(row["edge"])] for row in rows])
    for i, row in enumerate(rows):
        ids = [vocab[w] for w in ["<query>", *row["words"]]]
        x[i, : len(ids)] = torch.tensor(ids)
        for j, name in row["labels"].items():
            tags[i, j] = o.ROLES.index(name)
    model = o.Decoder(len(vocab))
    print(len(rows), sum(p.numel() for p in model.parameters()), "parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for epoch in range(12):
        losses = []
        for idx in torch.randperm(len(rows)).split(96):
            a, b, c = model(x[idx])
            loss = (
                cross_entropy(a, y[idx, 0])
                + cross_entropy(b, y[idx, 1])
                + cross_entropy(c.transpose(1, 2), tags[idx])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.detach().item())
        print(epoch + 1, sum(losses) / len(losses), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(vocab=vocab, state=model.state_dict()), path)
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--initial", action="store_true")
    args = p.parse_args()
    train(args.output, args.initial)
