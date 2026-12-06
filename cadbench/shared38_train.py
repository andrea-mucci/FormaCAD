"""Fine-tune across registered procedural edits and screened real geometry."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import shared38 as s, fusion38_train as ft
from .organic16_mesh import check

q, v, f = s.q, s.v, s.f
digest = q.tools34.digest


def inputs(dataset, paired, field, editor):
    real = json.loads((dataset / "manifest.json").read_text())
    pairs = json.loads((paired / "manifest.json").read_text())
    ft.validate(dict(**real["groups"], paired_train=pairs["train"], paired_test=pairs["test"]))
    for split, n in (("train", 384), ("test", 192)):
        check(
            [r["index"] for r in pairs[split]] == list(v.data.ids(split)[:n]), "wrong paired split"
        )
    prior = torch.load(field, map_location="cpu", weights_only=True)
    check(
        prior["dataset"] == digest(dataset / "manifest.json")
        and prior["training_meshes"]
        == real["training_meshes"]
        == [r["key"] for r in real["groups"]["train"]]
        and real["private"] is True
        and real["weight_release"] == real["redistribution"] == "deny",
        "wrong training lineage",
    )
    parent = torch.load(editor, map_location="cpu", weights_only=True)
    check(parent["schema"] == v.SCHEMA, "wrong editor")
    return real["groups"], pairs


def fit(net, dataset, paired, real, rows, steps, device, seed):
    rng = np.random.default_rng(seed)
    net.train().to(device)
    opt = torch.optim.AdamW(
        [
            dict(params=net.field.parameters(), lr=0.00015),
            dict(params=net.editor.parameters(), lr=0.000025),
            dict(params=[net.queries, *net.pool.parameters(), *net.project.parameters()], lr=0.001),
        ]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    words, actions = q.base.language(q.curriculum())
    table = q.effects(device)
    # Cache paired data in half precision on the host to fit small GPUs.
    samples = []
    for row in rows:
        a = f.data.read(paired, row)
        r = v.data.organic28.design(row["index"])
        samples.append(
            (
                a["x"].astype(np.float16),
                a["truth"],
                a["t"],
                q.j.STATES.index((r["channels"], r["through"])),
                r["lobes"] - 3,
                q.j.continuous(r),
            )
        )
    real_cache = {}
    for i in range(steps):
        batch = [samples[k] for k in rng.integers(len(samples), size=2)]
        x, y, t, state, lobe, params = map(list, zip(*batch, strict=True))
        index = int(rng.integers(len(real)))
        if index not in real_cache:
            real_cache[index] = f.data.read(dataset / "cache", real[index])
        a = real_cache[index]
        x.append(f.data.view(a, rng.choice(f.data.CONDITIONS)))
        y.append(a["truth"])
        ids = rng.integers(len(words), size=len(t))
        act = actions[ids].to(device)
        st = torch.tensor(state, device=device)
        opt.zero_grad()
        grid, (intent, channels, lobes, p) = net(
            torch.as_tensor(np.stack(x), device=device),
            torch.as_tensor(np.stack(t), device=device),
            words[ids].to(device),
        )
        geometry = f.objective(
            grid, torch.as_tensor(np.stack(y), dtype=torch.float32, device=device), True
        )
        edit = (
            F.cross_entropy(intent, act)
            + F.cross_entropy(channels, st)
            + 0.5 * F.cross_entropy(lobes, torch.tensor(lobe, device=device))
            + 14 * F.mse_loss(p, torch.tensor(params, device=device))
            + 0.4 * q.result_loss(intent, channels, act, st, table)
        )
        loss = geometry + 0.2 * edit
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (i + 1) % 100 == 0:
            print(i + 1, float(geometry.detach()), float(edit.detach()), flush=True)
    return net.cpu().eval()


def verify_pairs(views, editor, paired, pairs):
    parent = torch.load(editor, map_location="cpu", weights_only=True)
    for split, rows in pairs.items():
        path = views / f"{split}.npz"
        check(digest(path) == parent["data"][split], "wrong editor dataset")
        with np.load(path, allow_pickle=False) as z:
            check(
                z["hashes"][: len(rows)].tolist() == [r["key"] for r in rows],
                "wrong paired geometry",
            )
            initial = z["initial"]
            for row, t in zip(rows, initial[: len(rows)], strict=True):
                with np.load(paired / (row["key"] + ".npz"), allow_pickle=False) as a:
                    check(np.array_equal(a["t"], t), "changed editor observation")


def run(dataset, paired, field, editor, views, output, steps, seed, device):
    check(steps > 0, "empty schedule")
    real, pairs = inputs(dataset, paired, field, editor)
    verify_pairs(views, editor, paired, pairs)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net = s.Shared(f.load(field), v.load(editor)[0][0])
    start = time.monotonic()
    fit(net, dataset, paired, real["train"], pairs["train"], steps, device, seed)
    meta = dict(
        schema=s.SCHEMA,
        private=True,
        redistribution="deny",
        weight_release="deny",
        size=net.editor.size,
        vocab=q.m.VOCAB,
        actions=q.m.ACTIONS,
        seed=seed,
        device=device,
        steps=steps,
        seconds=time.monotonic() - start,
        parameters=sum(p.numel() for p in net.parameters()),
        trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
        field=digest(field),
        editor=digest(editor),
        dataset=digest(dataset / "manifest.json"),
        paired=digest(paired / "manifest.json"),
    )
    with (output / "shared.pt").open("xb") as stream:
        torch.save(dict(meta, weights=net.state_dict()), stream)
    q.tools34.save(output / "fit.json", meta)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "paired", "field", "editor", "views", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seed", type=int, default=3801)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(**vars(p.parse_args()))
