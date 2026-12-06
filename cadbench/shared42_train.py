"""Fine-tune matched shared editors with and without rendered camera residuals."""

import argparse
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import shared42_real as real
from .organic16_mesh import check

m, s = real.m, real.s
q, fit = m.q, s.fit


def loss(net, train, other, i, j, words, act, table):
    planes = torch.cat((train["planes"][i], other["planes"][j]))
    truth = torch.cat((train["truth"][i], other["truth"][j]))
    st, lb, p = (train[k][i] for k in ("state", "lobes", "params"))
    (a, h, lobes, pred), maps, aux = net(train["t"][i], planes, train["features"][i], words)
    n, g = st.new_tensor(m.j.STATES)[st].T
    # The generator's unused floor fraction is not observable on through-only designs.
    mask = torch.ones_like(p)
    mask[:, 3] = n != g
    residual = F.smooth_l1_loss(pred, p, beta=0.015, reduction="none")
    return (
        F.cross_entropy(a, act)
        + F.cross_entropy(h, st)
        + 0.5 * F.cross_entropy(lobes, lb)
        + 0.4 * q.result_loss(a, h, act, st, table)
        + 0.5 * F.cross_entropy(aux, st)
        + F.binary_cross_entropy_with_logits(maps, truth)
        + 0.25 * fit.topology_loss(maps, truth)
        + 10 * (mask * residual).mean()
        + s.metric(pred, p, st, lb)
    )


def train(net, paired, other, steps, device, seed):
    torch.manual_seed(seed)
    net.to(device).train()
    net.parent.eval()
    x = m.inputs(paired["features"], net.arm)
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.001))
    groups = [q.base.language((g,))[0].to(device) for g in q.curriculum()]
    table = q.effects(device)
    act = torch.arange(5, device=device).repeat_interleave(6)
    blocks = [
        p
        for k, p in net.model.named_parameters()
        if p.requires_grad and not k.startswith("editor.")
    ]
    opt = torch.optim.AdamW(
        [
            dict(params=net.model.editor.parameters(), lr=0.000025),
            dict(params=blocks, lr=0.00025),
            dict(params=net.inject.parameters(), lr=0.001),
            dict(params=net.delta.parameters(), lr=0.001),
        ],
        fused=True if device == "cuda" else None,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    pairs = fit.order(len(x), len(act), steps)
    views = fit.order(len(other["truth"]), 12, steps)
    generator = torch.Generator().manual_seed(seed)
    for step, (i, j) in enumerate(zip(pairs, views, strict=True)):
        words = torch.cat([g[torch.randint(len(g), (6,), generator=generator)] for g in groups])
        value = loss(net, paired, other, i, j, words, act, table)
        opt.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(net.arm, step + 1, float(value.detach()), flush=True)
    return net.cpu().eval()


def lineage(parent, cache, release):
    a, b = s.data.read(cache), s.data.read(release)
    check(
        a["parent"] == b["hashes"]["parent"] == s.digest(parent)
        and a["dataset"] == b["hashes"]["dataset"],
        "wrong paired or real release",
    )
    return dict(
        parent=a["parent"],
        dataset=a["dataset"],
        cache=s.digest(cache / "manifest.json"),
        release=s.digest(release / "manifest.json"),
    )


def captures(cache, split):
    parts = [s.c.read(cache, split + "_" + k) for k in m.data.CONDITIONS]
    ids = parts[0]["ids"]
    check(
        1 <= len(ids) <= 100000
        and ids == list(range(m.data.START[split], m.data.START[split] + len(ids)))
        and all(
            a["ids"] == ids
            and all(len(a[k]) == len(ids) for k in ("t", "planes", "features", "truth"))
            for a in parts
        ),
        "wrong split or missing pairs",
    )
    return parts


def run(old, previous, last, parent, cache, release, output, steps, seed, device):
    check(steps > 0, "empty schedule")
    hashes = lineage(parent, cache, release)
    history = s.data.read(release)["hashes"]
    for k, root in dict(old=old, previous=previous, last=last).items():
        check(history[k] == s.digest(root / "manifest.json"), "changed history")
    parts = captures(cache, "train")
    paired = fit.prior.join(parts, ("t", "planes", "truth", "features"), device)
    ids = sum((p["ids"] for p in parts), [])
    paired.update({k: v.to(device) for k, v in fit.prior.labels(ids).items()})
    other = fit.prior.join(
        [
            s.c.read(root, k)
            for root, k in (
                (old, "real"),
                (old, "extra"),
                (previous, "real"),
                (last, "training"),
                (release, "training"),
            )
        ],
        ("planes", "truth"),
        device,
    )
    output.mkdir(parents=True)
    for arm in reversed(m.ARMS):
        torch.manual_seed(seed)
        net = m.Shared(s.m.load(parent), arm)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        train(net, paired, other, steps, device, seed)
        check(hashes == lineage(parent, cache, release), "changed inputs")
        meta = dict(
            **m.PRIVATE,
            schema=m.SCHEMA,
            arm=arm,
            hashes=hashes,
            seed=seed,
            steps=steps,
            device=device,
            vocab=q.m.VOCAB,
            actions=q.m.ACTIONS,
            training_designs=len(set(ids)),
            paired_views=len(ids),
            real_views=len(other["truth"]),
            seconds=time.monotonic() - start,
            parameters=sum(p.numel() for p in net.parameters()),
            trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
            peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else None,
            torch_version=str(torch.__version__),
        )
        torch.save(dict(meta, weights=net.state_dict()), output / (arm + ".pt"))
        m.f.organic16.write(output / (arm + ".json"), meta)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in "old previous last parent cache release output".split():
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(p.parse_args()))
