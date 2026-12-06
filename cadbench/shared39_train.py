"""Fit paired connected and disconnected models on identical examples and updates."""

import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import shared39_cache as c
from .organic16_mesh import check

m, q, tr = c.m, c.q, c.tr


def labels(ids):
    r = [tr.v.data.organic28.design(i) for i in ids]
    return dict(
        state=torch.tensor([q.j.STATES.index((a["channels"], a["through"])) for a in r]),
        lobes=torch.tensor([a["lobes"] - 3 for a in r]),
        params=torch.tensor([q.j.continuous(a) for a in r]),
    )


def join(parts, keys, device):
    return {k: torch.cat([p[k] for p in parts]).to(device) for k in keys}


def fit(net, train, real, steps, device, seed):
    torch.manual_seed(seed)
    net.train().to(device)
    table = q.effects(device)
    groups = [q.base.language((g,))[0].to(device) for g in q.curriculum()]
    act = torch.arange(5, device=device).repeat_interleave(6)
    aux = [p for k, p in net.named_parameters() if not k.startswith(("field.", "editor."))]
    opt = torch.optim.AdamW(
        [dict(params=aux, lr=0.0015), dict(params=net.editor.parameters(), lr=0.000035)]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    # Exhaust each shuffled split before repeating. Both arms see the same batches.
    def order(n, b):
        return (
            torch.cat([torch.randperm(n) for _ in range((steps * b + n - 1) // n)])[: steps * b]
            .reshape(steps, b)
            .to(device)
        )

    pairs = order(len(train["t"]), len(act))
    other = order(len(real["truth"]), 12)
    for step, (i, j) in enumerate(zip(pairs, other, strict=True)):
        words = torch.cat([g[torch.randint(len(g), (6,))] for g in groups])
        st = train["state"][i]
        inputs = torch.cat((train["planes"][i], real["planes"][j]))
        target = torch.cat((train["truth"][i], real["truth"][j]))
        obs, maps, aux_state = net.bridge(train["t"][i], inputs)
        a, h, lobes, p = net.editor(obs, words)
        loss = (
            F.cross_entropy(a, act)
            + F.cross_entropy(h, st)
            + 0.5 * F.cross_entropy(lobes, train["lobes"][i])
            + 14 * F.mse_loss(p, train["params"][i])
            + 0.4 * q.result_loss(a, h, act, st, table)
            + 0.5 * F.cross_entropy(aux_state, st)
            + F.binary_cross_entropy_with_logits(maps, target)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(net.connected, step + 1, float(loss.detach()), flush=True)
    return net.cpu().eval()


def run(cache, parent, editor, output, steps, device, seed):
    check(steps > 0, "empty schedule")
    manifest = json.loads((cache / "manifest.json").read_text())
    check(
        manifest["hashes"]["parent"] == tr.digest(parent)
        and manifest["hashes"]["editor"] == tr.digest(editor),
        "changed parents",
    )
    paired = [c.read(cache, k) for k in ("old_train", "train")]
    train = join(paired, ("t", "planes", "truth"), device)
    ids = paired[0]["ids"] + paired[1]["ids"]
    train.update({k: v.to(device) for k, v in labels(ids).items()})
    real = join(
        [c.read(cache, k) for k in ("real", "extra") if k in manifest["files"]],
        ("planes", "truth"),
        device,
    )
    output.mkdir(parents=True, exist_ok=False)
    for connected in (True, False):
        torch.manual_seed(seed)
        net = m.Shared(m.s.load(parent).field, tr.v.load(editor)[0][0], connected)
        start = time.monotonic()
        fit(net, train, real, steps, device, seed)
        meta = dict(
            schema=m.SCHEMA,
            private=True,
            redistribution="deny",
            weight_release="deny",
            connected=connected,
            size=net.editor.size,
            vocab=q.m.VOCAB,
            actions=q.m.ACTIONS,
            seed=seed,
            device=device,
            steps=steps,
            seconds=time.monotonic() - start,
            parameters=sum(p.numel() for p in net.parameters()),
            trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
            cache=tr.digest(cache / "manifest.json"),
            parents=manifest["hashes"],
            paired=len(ids),
            real_views=len(real["truth"]),
            torch_version=str(torch.__version__),
        )
        name = "connected" if connected else "control"
        torch.save(dict(meta, weights=net.state_dict()), output / (name + ".pt"))
        q.tools34.save(output / (name + ".json"), meta)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "parent", "editor", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=3901)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(p.parse_args()))
