"""Train only the reliability attention on synthetic training splits."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from . import adaptive25 as a, organic16 as o, unified24, unified24_train as old
from .organic16_mesh import check


def data(folder, extra):
    batches = [
        old.read(f)[:2] for f in [folder / "train.pt", folder / "mixed.pt", extra / "extra.pt"]
    ]
    check([len(x) for x, y in batches] == [400, 420, 360], "unexpected training splits")
    x, y = map(torch.cat, zip(*batches, strict=True))
    # Reversing the vertical sequence changes which opening comes first.
    return torch.cat((x, x.flip(2))), torch.cat((y, y.flip(1)))


@torch.no_grad()
def cache(model, x):
    chunks = []
    for mask in ([True, True], [True, False], [False, True]):
        for block in x.split(128):
            chunks.append(model.evidence(block, torch.tensor(mask).expand(len(block), 2)))
    return tuple(map(torch.cat, zip(*chunks, strict=True)))


def fit(parent, x, y, seed=2501, steps=900):
    torch.manual_seed(seed)
    m = a.Model().eval()
    missing, extra = m.load_state_dict(parent.state_dict(), strict=False)
    check(
        not extra and missing and all(k.startswith("attention25.") for k in missing),
        "changed parent architecture",
    )
    bank = cache(m, x)
    labels = torch.stack((y // 4, y % 4), -1)
    opt = torch.optim.AdamW(m.attention25.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    for _ in range(steps):
        i = torch.randint(len(x), (64,))
        modes = torch.randint(6, (64,)).clamp_max(2)
        # Two thirds of examples use both observations.
        modes = torch.where(modes == 2, 0, modes + 1)
        j = i + len(x) * modes
        probs, _ = m.attention25(*(v[j] for v in bank))
        # A small uniform floor bounds the cost when all sources miss the target.
        loss = F.nll_loss((probs * 0.996 + 0.001).log().reshape(-1, 4), labels[i].flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.attention25.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    for k, v in parent.state_dict().items():
        check(torch.equal(v, m.state_dict()[k]), "parent weights changed")
    return m.eval()


def run(parents, data24, extra, output):
    x, y = data(data24, extra)
    output.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(parents):
        seed = 2501 + i
        dest = output / ("model.pt" if i == 0 else f"seed-{seed}.pt")
        check(not dest.exists(), "choose fresh output")
        model = fit(unified24.load(path), x, y, seed)
        torch.save(dict(schema=a.SCHEMA, sources=a.SOURCES, model=model.state_dict()), dest)
        info = dict(
            seed=seed,
            steps=900,
            parent=o.digest(path.read_bytes()),
            designs=len(y) // 2,
            parameters=sum(p.numel() for p in model.parameters()),
            trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
        o.write(dest.with_suffix(".json"), info)
        print(seed, info["parameters"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parents", type=Path, nargs="+", required=True)
    for k in ("data24", "extra", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(2)
    run(**vars(p.parse_args()))
