"""Train the entire program from one unsegmented prompt with teacher forcing."""

import argparse
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from . import whole6 as w, whole6_data as data


def train(path, initial=False):
    torch.manual_seed(612)
    torch.set_num_threads(3)
    rows = list(data.training(initial=initial))
    vocab = {k: i + 1 for i, k in enumerate(sorted({t for r in rows for t in r["words"]}))}
    print(vocab, flush=True)
    x = torch.zeros((len(rows), max(len(r["words"]) for r in rows)), dtype=torch.long)
    roles = torch.full_like(x, -100)
    y = torch.full((len(rows), 6), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        x[i, : len(r["words"])] = torch.tensor([vocab[t] for t in r["words"]])
        roles[i, list(r["values"])] = torch.tensor([w.ROLES.index(k) for k in r["roles"]])
        code = ["start", *r["operations"], "end"]
        y[i, : len(code)] = torch.tensor([w.OPS.index(t) for t in code])
    net = w.Model(len(vocab) + 1)
    print(sum(p.numel() for p in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for epoch in range(15):
        losses = []
        for ids in torch.randperm(len(rows)).split(96):
            h = net.encode(x[ids])
            pred = net.decode(h, x[ids].eq(0), y[ids, :-1].clamp_min(0))
            loss = cross_entropy(pred.transpose(1, 2), y[ids, 1:]) + cross_entropy(
                net.copy(h).transpose(1, 2), roles[ids]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        print(epoch + 1, sum(losses) / len(losses), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(vocab=vocab, state=net.state_dict()), path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--initial", action="store_true")
    args = p.parse_args()
    train(args.output, args.initial)
