"""Fine-tune matched shared editors with and without rendered camera residuals."""

import formacad.models.channel_edits as channel_edits_module
import formacad.models.channel_encoder as channel_encoder_module
import formacad.models.feedback_encoder as feedback_encoder_module
import formacad.models.intent_encoder as intent_encoder_module
import formacad.models.measured_encoder as measured_encoder_module
import formacad.models.metric_encoder as metric_encoder_module
import formacad.data.metric_examples as metric_examples_module
import formacad.data.observation_cache as observation_cache_module
import formacad.data.shared_feedback_examples as shared_feedback_examples_module
import formacad.data.sources as sources_module
import formacad.models.train_channel_encoder as train_channel_encoder_module
import formacad.models.train_late_fusion as train_late_fusion_module
import formacad.models.train_metric_encoder as train_metric_encoder_module
import argparse
import os
from pathlib import Path
import time

import torch
from torch.nn import functional

import formacad.data.real_sections as real_sections_module  # noqa: F401  (legacy module export)
from formacad.data.mesh_io import check


def loss(net, train, other, i, j, words, act, table):
    planes = torch.cat((train["planes"][i], other["planes"][j]))
    truth = torch.cat((train["truth"][i], other["truth"][j]))
    st, lb, p = (train[k][i] for k in ("state", "lobes", "params"))
    (a, h, lobes, pred), maps, aux = net(train["t"][i], planes, train["features"][i], words)
    n, g = st.new_tensor(channel_encoder_module.STATES)[st].T
    # The generator's unused floor fraction is not observable on through-only designs.
    mask = torch.ones_like(p)
    mask[:, 3] = n != g
    residual = functional.smooth_l1_loss(pred, p, beta=0.015, reduction="none")
    return (
        functional.cross_entropy(a, act)
        + functional.cross_entropy(h, st)
        + 0.5 * functional.cross_entropy(lobes, lb)
        + 0.4 * intent_encoder_module.result_loss(a, h, act, st, table)
        + 0.5 * functional.cross_entropy(aux, st)
        + functional.binary_cross_entropy_with_logits(maps, truth)
        + 0.25 * train_metric_encoder_module.topology_loss(maps, truth)
        + 10 * (mask * residual).mean()
        + measured_encoder_module.metric(pred, p, st, lb)
    )


def train(net, paired, other, steps, device, seed):
    torch.manual_seed(seed)
    net.to(device).train()
    net.parent.eval()
    x = feedback_encoder_module.inputs(paired["features"], net.arm)
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.001))
    groups = [
        train_channel_encoder_module.language((g,))[0].to(device)
        for g in intent_encoder_module.curriculum()
    ]
    table = intent_encoder_module.effects(device)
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
    pairs = train_metric_encoder_module.order(len(x), len(act), steps)
    views = train_metric_encoder_module.order(len(other["truth"]), 12, steps)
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
    a, b = metric_examples_module.read(cache), metric_examples_module.read(release)
    check(
        a["parent"] == b["hashes"]["parent"] == measured_encoder_module.digest(parent)
        and a["dataset"] == b["hashes"]["dataset"],
        "wrong paired or real release",
    )
    return dict(
        parent=a["parent"],
        dataset=a["dataset"],
        cache=measured_encoder_module.digest(cache / "manifest.json"),
        release=measured_encoder_module.digest(release / "manifest.json"),
    )


def captures(cache, split):
    parts = [
        observation_cache_module.read(cache, split + "_" + k)
        for k in shared_feedback_examples_module.CONDITIONS
    ]
    ids = parts[0]["ids"]
    check(
        1 <= len(ids) <= 100000
        and ids
        == list(
            range(
                shared_feedback_examples_module.START[split],
                shared_feedback_examples_module.START[split] + len(ids),
            )
        )
        and all(
            a["ids"] == ids
            and all(len(a[k]) == len(ids) for k in ("t", "planes", "features", "truth"))
            for a in parts
        ),
        "wrong split or missing pairs",
    )
    return parts


def configure_determinism():
    """Call in a fresh training interpreter before CUDA initialization."""
    if torch.cuda.is_initialized():
        raise RuntimeError("deterministic training requires a fresh process")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def run(
    old, previous, last, parent, cache, release, output, steps, seed, device, deterministic=False
):
    if deterministic:
        configure_determinism()
    check(steps > 0, "empty schedule")
    hashes = lineage(parent, cache, release)
    history = metric_examples_module.read(release)["hashes"]
    for k, root in dict(old=old, previous=previous, last=last).items():
        check(
            history[k] == measured_encoder_module.digest(root / "manifest.json"), "changed history"
        )
    parts = captures(cache, "train")
    paired = train_late_fusion_module.join(parts, ("t", "planes", "truth", "features"), device)
    ids = sum((p["ids"] for p in parts), [])
    paired.update({k: v.to(device) for k, v in train_late_fusion_module.labels(ids).items()})
    other = train_late_fusion_module.join(
        [
            observation_cache_module.read(root, k)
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
    for arm in reversed(feedback_encoder_module.ARMS):
        torch.manual_seed(seed)
        net = feedback_encoder_module.Shared(metric_encoder_module.load(parent), arm)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        train(net, paired, other, steps, device, seed)
        check(hashes == lineage(parent, cache, release), "changed inputs")
        meta = dict(
            **feedback_encoder_module.PRIVATE,
            schema=feedback_encoder_module.SCHEMA,
            arm=arm,
            hashes=hashes,
            seed=seed,
            steps=steps,
            device=device,
            vocab=channel_edits_module.VOCAB,
            actions=channel_edits_module.ACTIONS,
            training_designs=len(set(ids)),
            paired_views=len(ids),
            real_views=len(other["truth"]),
            seconds=time.monotonic() - start,
            parameters=sum(p.numel() for p in net.parameters()),
            trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
            peak_allocated=torch.cuda.max_memory_allocated() if device == "cuda" else None,
            torch_version=str(torch.__version__),
        )
        if deterministic:
            meta["deterministic"] = True
        torch.save(dict(meta, weights=net.state_dict()), output / (arm + ".pt"))
        sources_module.write(output / (arm + ".json"), meta)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for k in "old previous last parent cache release output".split():
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(p.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "real": "real_sections_module",
        "m": "feedback_encoder_module",
        "s": "measured_encoder_module",
        "q": "intent_encoder_module",
        "fit": "train_metric_encoder_module",
    },
)
