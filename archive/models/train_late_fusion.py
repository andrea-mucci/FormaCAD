"""Fit paired connected and disconnected models on identical examples and updates."""

import formacad.inspect.adapters as adapters_module
import formacad.models.channel_edits as channel_edits_module
import formacad.models.channel_encoder as channel_encoder_module
import formacad.data.fluted as fluted_module
import formacad.models.intent_encoder as intent_encoder_module
import formacad.models.late_fusion as late_fusion_module
import formacad.models.shared_encoder as shared_encoder_module
import formacad.models.train_channel_encoder as train_channel_encoder_module
import formacad.models.train_shared as train_shared_module
import formacad.data.views as views_module
import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional

import formacad.data.observation_cache as observation_cache_module
from formacad.data.mesh_io import check


def labels(ids):
    r = [fluted_module.design(i) for i in ids]
    return dict(
        state=torch.tensor(
            [channel_encoder_module.STATES.index((a["channels"], a["through"])) for a in r]
        ),
        lobes=torch.tensor([a["lobes"] - 3 for a in r]),
        params=torch.tensor([channel_encoder_module.continuous(a) for a in r]),
    )


def join(parts, keys, device):
    return {k: torch.cat([p[k] for p in parts]).to(device) for k in keys}


def fit(net, train, real, steps, device, seed):
    torch.manual_seed(seed)
    net.train().to(device)
    table = intent_encoder_module.effects(device)
    groups = [
        train_channel_encoder_module.language((g,))[0].to(device)
        for g in intent_encoder_module.curriculum()
    ]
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
            functional.cross_entropy(a, act)
            + functional.cross_entropy(h, st)
            + 0.5 * functional.cross_entropy(lobes, train["lobes"][i])
            + 14 * functional.mse_loss(p, train["params"][i])
            + 0.4 * intent_encoder_module.result_loss(a, h, act, st, table)
            + 0.5 * functional.cross_entropy(aux_state, st)
            + functional.binary_cross_entropy_with_logits(maps, target)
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
        manifest["hashes"]["parent"] == train_shared_module.digest(parent)
        and manifest["hashes"]["editor"] == train_shared_module.digest(editor),
        "changed parents",
    )
    paired = [observation_cache_module.read(cache, k) for k in ("old_train", "train")]
    train = join(paired, ("t", "planes", "truth"), device)
    ids = paired[0]["ids"] + paired[1]["ids"]
    train.update({k: v.to(device) for k, v in labels(ids).items()})
    real = join(
        [
            observation_cache_module.read(cache, k)
            for k in ("real", "extra")
            if k in manifest["files"]
        ],
        ("planes", "truth"),
        device,
    )
    output.mkdir(parents=True, exist_ok=False)
    for connected in (True, False):
        torch.manual_seed(seed)
        net = late_fusion_module.Shared(
            shared_encoder_module.load(parent).field, views_module.load(editor)[0][0], connected
        )
        start = time.monotonic()
        fit(net, train, real, steps, device, seed)
        meta = dict(
            schema=late_fusion_module.SCHEMA,
            private=True,
            redistribution="deny",
            weight_release="deny",
            connected=connected,
            size=net.editor.size,
            vocab=channel_edits_module.VOCAB,
            actions=channel_edits_module.ACTIONS,
            seed=seed,
            device=device,
            steps=steps,
            seconds=time.monotonic() - start,
            parameters=sum(p.numel() for p in net.parameters()),
            trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
            cache=train_shared_module.digest(cache / "manifest.json"),
            parents=manifest["hashes"],
            paired=len(ids),
            real_views=len(real["truth"]),
            torch_version=str(torch.__version__),
        )
        name = "connected" if connected else "control"
        torch.save(dict(meta, weights=net.state_dict()), output / (name + ".pt"))
        adapters_module.save(output / (name + ".json"), meta)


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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "c": "observation_cache_module",
        "m": "late_fusion_module",
        "q": "intent_encoder_module",
        "tr": "train_shared_module",
    },
)
