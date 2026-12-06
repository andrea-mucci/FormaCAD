"""Matched training schedules for the two Gen-7 transformer widths and depths."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import torch
from torch.nn.functional import cross_entropy
from . import whole7 as w, whole7_data as data


def save_atomic(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            torch.save(obj, tmp)
            tmp.flush()
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    pending.replace(path)


def train(path, *, small=False, extra=(), epochs=12, state=None, resume=False):
    path = Path(path)
    state = Path(state) if state is not None else None
    if epochs < 1 or (resume and state is None):
        raise ValueError("Supply positive epochs and a state path when resuming.")
    if state is not None:
        if state.resolve() == path.resolve():
            raise ValueError("Keep the recovery state separate from the model.")
        if state.exists() and not resume:
            raise FileExistsError("State exists. Use resume or choose a new path.")

    config = dict(
        seed=710,
        shuffle_seed=711,
        threads=3,
        batch=64,
        clip=1,
        lr=0.003 if small else 0.001,
        minimum_lr=0.0002,
    )
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["threads"])
    rows = [data.supervise(r["text"], r["request"]) for r in data.training()]
    count = len(rows)
    rows.extend(data.supervise(r["text"], r["request"]) for r in extra)
    vocab = {k: i + 1 for i, k in enumerate(sorted({t for r in rows for t in r["words"]}))}
    x = torch.zeros((len(rows), max(len(r["words"]) for r in rows)), dtype=torch.long)
    labels = torch.full((*x.shape, 3), -100, dtype=torch.long)
    y = torch.full((len(rows), 6), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        x[i, : len(r["words"])] = torch.tensor([vocab[t] for t in r["words"]])
        labels[i, r["indices"]] = torch.tensor(
            [
                [a["owner"], w.ROLES.index(a["field"]), w.LINKS.index(a["link"])]
                for a in r["trace"]["arguments"]
            ]
        )
        seq = ["start", *r["trace"]["operations"], "end"]
        y[i, : len(seq)] = torch.tensor([w.OPS.index(t) for t in seq])
    net = w.Model(len(vocab) + 1, small)
    print(sum(p.numel() for p in net.parameters()), len(rows), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=config["minimum_lr"])
    generator = torch.Generator().manual_seed(config["shuffle_seed"])
    history = []
    if state is not None:
        settings = dict(
            version=1,
            config=config,
            torch=str(torch.__version__),
            small=small,
            epochs=epochs,
            synthetic=count,
            corpus=sha256(
                json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        if resume:
            saved = torch.load(state, map_location="cpu", weights_only=True)
            if saved["settings"] != settings:
                raise ValueError("Training corpus or settings differ from recovery state.")
            history = saved["loss"]
            if not 1 <= len(history) <= epochs:
                raise ValueError("Invalid completed epoch count.")
            net.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["scheduler"])
            generator.set_state(saved["shuffle"])
            torch.set_rng_state(saved["rng"])
    for epoch in range(len(history), epochs):
        losses = []
        for ids in torch.randperm(len(rows), generator=generator).split(config["batch"]):
            h = net.encode(x[ids])
            pred = net.decode(h, x[ids].eq(0), y[ids, :-1].clamp_min(0))
            loss = cross_entropy(pred.transpose(1, 2), y[ids, 1:])
            active = labels[ids, :, 0] != -100
            for j, head in enumerate(net.heads):
                loss = loss + cross_entropy(head(h[active]), labels[ids, :, j][active])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), config["clip"])
            opt.step()
            losses.append(loss.item())
        schedule.step()
        history.append(round(sum(losses) / len(losses), 6))
        if state is not None:
            save_atomic(
                dict(
                    settings=settings,
                    loss=history,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=schedule.state_dict(),
                    shuffle=generator.get_state(),
                    rng=torch.get_rng_state(),
                ),
                state,
            )
        print(epoch + 1, history[-1], flush=True)
    save_atomic(
        dict(
            vocab=vocab,
            state=net.state_dict(),
            small=small,
            synthetic=count,
            extra=len(rows) - count,
            loss=history,
        ),
        path,
    )
    w.load.cache_clear()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--small", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--state", type=Path, help="Write a separate recovery snapshot after each epoch")
    p.add_argument("--resume", action="store_true", help="Continue from the supplied state")
    args = p.parse_args()
    train(args.output, small=args.small, state=args.state, resume=args.resume)
