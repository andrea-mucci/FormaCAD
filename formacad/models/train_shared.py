"""Fine-tune across registered procedural edits and screened real geometry."""

import formacad.inspect.adapters as adapters_module
import formacad.models.channel_edits as channel_edits_module
import formacad.models.channel_encoder as channel_encoder_module
import formacad.data.fluted as fluted_module
import formacad.data.fusion_examples as fusion_examples_module
import formacad.models.fusion as fusion_module
import formacad.models.intent_encoder as intent_encoder_module
import formacad.models.train_channel_encoder as train_channel_encoder_module
import formacad.data.view_examples as view_examples_module
import formacad.data.views as views_module
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as functional

import formacad.models.shared_encoder as shared_encoder_module
import formacad.models.train_fusion as train_fusion_module
from formacad.data.mesh_io import check

digest = adapters_module.digest


def inputs(dataset, paired, field, editor):
    real = json.loads((dataset / "manifest.json").read_text())
    pairs = json.loads((paired / "manifest.json").read_text())
    train_fusion_module.validate(
        dict(**real["groups"], paired_train=pairs["train"], paired_test=pairs["test"])
    )
    for split, n in (("train", 384), ("test", 192)):
        check(
            [r["index"] for r in pairs[split]] == list(view_examples_module.ids(split)[:n]),
            "wrong paired split",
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
    check(parent["schema"] == views_module.SCHEMA, "wrong editor")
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
    words, actions = train_channel_encoder_module.language(intent_encoder_module.curriculum())
    table = intent_encoder_module.effects(device)
    # Cache paired data in half precision on the host to fit small GPUs.
    samples = []
    for row in rows:
        a = fusion_examples_module.read(paired, row)
        r = fluted_module.design(row["index"])
        samples.append(
            (
                a["x"].astype(np.float16),
                a["truth"],
                a["t"],
                channel_encoder_module.STATES.index((r["channels"], r["through"])),
                r["lobes"] - 3,
                channel_encoder_module.continuous(r),
            )
        )
    real_cache = {}
    for i in range(steps):
        batch = [samples[k] for k in rng.integers(len(samples), size=2)]
        x, y, t, state, lobe, params = map(list, zip(*batch, strict=True))
        index = int(rng.integers(len(real)))
        if index not in real_cache:
            real_cache[index] = fusion_examples_module.read(dataset / "cache", real[index])
        a = real_cache[index]
        x.append(fusion_examples_module.view(a, rng.choice(fusion_examples_module.CONDITIONS)))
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
        geometry = fusion_module.objective(
            grid, torch.as_tensor(np.stack(y), dtype=torch.float32, device=device), True
        )
        edit = (
            functional.cross_entropy(intent, act)
            + functional.cross_entropy(channels, st)
            + 0.5 * functional.cross_entropy(lobes, torch.tensor(lobe, device=device))
            + 14 * functional.mse_loss(p, torch.tensor(params, device=device))
            + 0.4 * intent_encoder_module.result_loss(intent, channels, act, st, table)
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
    net = shared_encoder_module.Shared(fusion_module.load(field), views_module.load(editor)[0][0])
    start = time.monotonic()
    fit(net, dataset, paired, real["train"], pairs["train"], steps, device, seed)
    meta = dict(
        schema=shared_encoder_module.SCHEMA,
        private=True,
        redistribution="deny",
        weight_release="deny",
        size=net.editor.size,
        vocab=channel_edits_module.VOCAB,
        actions=channel_edits_module.ACTIONS,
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
    adapters_module.save(output / "fit.json", meta)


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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "s": "shared_encoder_module",
        "ft": "train_fusion_module",
        "q": "intent_encoder_module",
        "v": "views_module",
        "f": "fusion_module",
    },
)
