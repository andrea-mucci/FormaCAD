"""Matched continuation of compact and widened editors with topology supervision."""

import formacad.inspect.adapters as adapters_module
import formacad.models.channel_edits as channel_edits_module
import formacad.models.intent_encoder as intent_encoder_module
import formacad.models.late_fusion as late_fusion_module
import formacad.data.observation_cache as observation_cache_module
import formacad.models.train_channel_encoder as train_channel_encoder_module
import formacad.models.train_shared as train_shared_module
import argparse
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as functional

import formacad.models.metric_encoder as metric_encoder_module
import formacad.models.train_late_fusion as train_late_fusion_module
import formacad.data.metric_examples as metric_examples_module
from formacad.data.mesh_io import check


def local_euler(p):
    """Expected V-E+F under independent pixels, using 4-connected material."""
    # Anchor each edge or filled square at its top left occupied pixel.
    x = functional.pad(p, (0, 1, 0, 1))
    right, down, diag = x[..., :-1, 1:], x[..., 1:, :-1], x[..., 1:, 1:]
    return p * (1 - right - down + right * down * diag)


def topology_loss(logits, truth):
    # Compare contributions over overlapping neighborhoods to limit cancellation.
    delta = local_euler(logits.sigmoid()) - local_euler(truth)
    local = functional.avg_pool2d(delta, 8, stride=4, padding=4, divisor_override=1)
    return functional.smooth_l1_loss(local, torch.zeros_like(local))


def order(n, b, steps):
    return torch.cat([torch.randperm(n) for _ in range((steps * b + n - 1) // n)])[
        : steps * b
    ].reshape(steps, b)


def editor_rate(size):
    # Wider copies sum more contributions per output. Reduce the update above width 384.
    return 0.000025 * min(1.0, 2 / metric_encoder_module.WIDTHS[size])


def fit(net, train, real, steps, device, seed, fused=None, metric=None):
    torch.manual_seed(seed)
    net.train().to(device)
    net.field.eval()
    table = intent_encoder_module.effects(device)
    groups = [
        train_channel_encoder_module.language((g,))[0].to(device)
        for g in intent_encoder_module.curriculum()
    ]
    act = torch.arange(5, device=device).repeat_interleave(6)
    aux = [p for k, p in net.named_parameters() if not k.startswith(("field.", "editor."))]
    opt = torch.optim.AdamW(
        [
            dict(params=aux, lr=0.0006),
            dict(params=net.editor.parameters(), lr=editor_rate(net.editor.size)),
        ],
        fused=fused,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    pairs = order(len(train["t"]), len(act), steps)
    other = order(len(real["truth"]), 12, steps)
    # Sample on CPU independently of the width-dependent GPU dropout stream.
    generator = torch.Generator().manual_seed(seed)
    for step, (i, j) in enumerate(zip(pairs, other, strict=True)):
        words = torch.cat([g[torch.randint(len(g), (6,), generator=generator)] for g in groups])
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
            + 0.25 * topology_loss(maps, target)
        )
        if metric is not None:
            loss = loss + metric(p, train["params"][i], st, train["lobes"][i])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(net.editor.size, step + 1, float(loss.detach()), flush=True)
    return net.cpu().eval()


def lineage(old, cache, parent):
    a = train_shared_module.digest(old / "manifest.json")
    b = metric_examples_module.read(cache)
    meta = torch.load(parent, map_location="cpu", weights_only=True)
    check(meta["cache"] == a == b["old"], "incompatible caches")
    return dict(
        old=a,
        cache=train_shared_module.digest(cache / "manifest.json"),
        parent=train_shared_module.digest(parent),
    )


def run(old, cache, parent, output, steps, seed, device, wide_factor=None):
    check(steps > 0, "empty schedule")
    hashes = lineage(old, cache, parent)
    base = late_fusion_module.load(parent)
    paired = [observation_cache_module.read(old, k) for k in ("old_train", "train")] + [
        observation_cache_module.read(cache, "train")
    ]
    ids = sum((a["ids"] for a in paired), [])
    check(len(set(ids)) == len(ids) > 0, "repeated design")
    train = train_late_fusion_module.join(paired, ("t", "planes", "truth"), device)
    train.update({k: v.to(device) for k, v in train_late_fusion_module.labels(ids).items()})
    real = [observation_cache_module.read(old, k) for k in ("real", "extra")]
    if "real" in metric_examples_module.read(cache)["files"]:
        real.append(observation_cache_module.read(cache, "real"))
    real = train_late_fusion_module.join(real, ("planes", "truth"), device)
    output.mkdir(parents=True, exist_ok=False)
    sizes = metric_encoder_module.SIZES if wide_factor is None else (f"wide{wide_factor}",)
    fused = True if wide_factor is not None and device == "cuda" else None
    for size in sizes:
        torch.manual_seed(seed)
        net = metric_encoder_module.Shared(size).inherit(base)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        fit(net, train, real, steps, device, seed, fused)
        meta = dict(
            schema=metric_encoder_module.SCHEMA,
            private=True,
            redistribution="deny",
            weight_release="deny",
            size=size,
            vocab=channel_edits_module.VOCAB,
            actions=channel_edits_module.ACTIONS,
            seed=seed,
            fused_adamw=fused,
            editor_rate=editor_rate(size),
            device=device,
            steps=steps,
            seconds=time.monotonic() - start,
            peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else None,
            parameters=sum(p.numel() for p in net.parameters()),
            trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
            hashes=hashes,
            paired=len(ids),
            real_views=len(real["truth"]),
            torch_version=str(torch.__version__),
        )
        torch.save(dict(meta, weights=net.state_dict()), output / (size + ".pt"))
        adapters_module.save(output / (size + ".json"), meta)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "cache", "parent", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--wide-factor", type=int, choices=range(3, 17))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--seed", type=int, default=4001)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(p.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "m": "metric_encoder_module",
        "prior": "train_late_fusion_module",
        "data": "metric_examples_module",
        "q": "intent_encoder_module",
        "c": "observation_cache_module",
        "tr": "train_shared_module",
    },
)
