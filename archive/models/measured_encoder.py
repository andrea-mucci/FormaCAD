"""Continue a shared editor with real section examples and differentiable millimetre measurements."""

import formacad.inspect.adapters as adapters_module
import formacad.models.channel_edits as channel_edits_module
import formacad.models.channel_encoder as channel_encoder_module
import formacad.data.late_fusion_examples as late_fusion_examples_module
import formacad.models.metric_encoder as metric_encoder_module
import formacad.data.metric_examples as metric_examples_module
import formacad.data.observation_cache as observation_cache_module
import formacad.models.train_late_fusion as train_late_fusion_module
import formacad.models.train_metric_encoder as train_metric_encoder_module
import formacad.models.train_shared as train_shared_module
import argparse
import os
from pathlib import Path
import time

import torch
from torch.nn import functional

import formacad.eval.metric_scores as metric_scores_module  # noqa: F401  (legacy module export)
from formacad.data.mesh_io import check

digest = train_shared_module.digest
START = dict(train=9100000, test=9300000)
ARMS = ("control", "expanded", "metric")


def landmarks(values, state, lobes):
    """Corresponding outer profile samples and channel datums, conditioned on labelled topology."""
    ranges = values.new_tensor(list(channel_encoder_module.RANGES.values()))
    v = ranges[:, 0] + values * (ranges[:, 1] - ranges[:, 0])
    r, height, bore, floor, flute, twist, waist, bend, aspect = v[:, :, None].unbind(1)
    channels, through = state.new_tensor(channel_encoder_module.STATES)[state].T[:, :, None]
    bore = torch.where(channels > 1, bore.clamp_max(0.25), bore)
    angle = torch.arange(48, device=v.device) * (2 * torch.pi / 48)
    radius = r * (1 + flute * torch.cos((lobes[:, None] + 3) * angle))
    points = []
    for h in (0, 0.25, 0.5, 0.75, 1):
        wave = torch.sin(v.new_tensor(h * torch.pi))
        size = radius * (1 + waist * wave)
        points.extend(
            (
                size * torch.cos(angle + h * twist) + r * bend * wave,
                size * torch.sin(angle + h * twist) * aspect,
            )
        )
    a = torch.arange(3, device=v.device)[None]
    valid = a < channels
    phase = 2 * torch.pi * a / channels + twist
    offset = 0.4 * r * (channels > 1)
    # Floor elevation is unobservable if every bore goes through.
    dims = torch.cat(
        (
            height,
            2 * r * bore,
            2 * r * bore * aspect,
            height * floor * (through < channels),
            valid * offset * phase.cos(),
            valid * offset * aspect * phase.sin(),
        ),
        1,
    )
    return torch.cat(points, 1), dims


def metric(pred, target, state, lobes):
    a, b = landmarks(pred, state, lobes)
    x, y = landmarks(target, state, lobes)
    return 0.08 * (functional.smooth_l1_loss(a, x) + functional.smooth_l1_loss(b, y))


def lineage(old, previous, parent):
    hashes = {k: digest(p / "manifest.json") for k, p in dict(old=old, previous=previous).items()}
    hashes["parent"] = digest(parent)
    meta = torch.load(parent, map_location="cpu", weights_only=True)
    check(
        meta["hashes"]["old"] == hashes["old"] == metric_examples_module.read(previous)["old"]
        and meta["hashes"]["cache"] == hashes["previous"]
        and meta["size"] == "large",
        "wrong parent",
    )
    return hashes


def prepare(
    old,
    previous,
    parent,
    dataset,
    paired,
    views,
    joint,
    earlier,
    extra,
    external,
    prior,
    new,
    batch,
    output,
    device,
):
    hashes = lineage(old, previous, parent)
    old_meta = metric_examples_module.read(old)["hashes"]
    for k, root in dict(dataset=dataset, paired=paired, new=earlier, extra=extra).items():
        check(old_meta[k] == digest(root / "manifest.json"), "changed historical dataset")
    prev = metric_examples_module.read(previous)
    check(prev["new"] == digest(prior / "manifest.json"), "wrong prior shapes")
    hist, excluded = late_fusion_examples_module.exclusions(dataset, paired, views, joint)
    hist["extra"] = metric_examples_module.read(extra)["rows"]
    for name, root in (("earlier", earlier), ("prior", prior), ("new", new)):
        groups = metric_examples_module.read(root)
        check(set(groups) == set(START), "wrong splits")
        for k, rows in groups.items():
            if name == "new":
                check(
                    all(
                        r["index"] == START[k] + i and r["key"] not in excluded
                        for i, r in enumerate(rows)
                    ),
                    "invalid new design",
                )
            hist[name + "_" + k] = rows
    indexes = set()
    for k in ("training", "evaluation"):
        info = prev["releases"][k]
        indexes.update(info["indexes"])
        hist["previous_" + k] = info["rows"]
    output.mkdir(parents=True, exist_ok=False)
    releases = metric_examples_module.releases(
        batch, external, extra, dataset, hist, output, indexes
    )
    net = metric_encoder_module.load(parent).to(device)
    files = {}
    for key in ("train", "test", "training", "evaluation"):
        real = key in releases
        rows = releases[key]["rows"] if real else hist["new_" + key]
        path = output / (key + ".pt")
        torch.save(
            observation_cache_module.collect(
                net, device, output if real else new, rows, real, legacy=False
            ),
            path,
        )
        files[key] = digest(path)
    adapters_module.save(
        output / "manifest.json",
        dict(
            private=True,
            redistribution="deny",
            weight_release="deny",
            hashes=hashes,
            new=digest(new / "manifest.json"),
            releases=releases,
            files=files,
        ),
    )


def train(old, previous, parent, cache, output, steps, seed, device):
    hashes = lineage(old, previous, parent)
    check(
        steps > 0 and metric_examples_module.read(cache)["hashes"] == hashes,
        "bad schedule or lineage",
    )
    hashes["cache"] = digest(cache / "manifest.json")
    pairs = [observation_cache_module.read(old, k) for k in ("old_train", "train")] + [
        observation_cache_module.read(root, "train") for root in (previous, cache)
    ]
    ids = sum((a["ids"] for a in pairs), [])
    check(len(set(ids)) == len(ids), "duplicate training design")
    paired = train_late_fusion_module.join(pairs, ("t", "planes", "truth"), device)
    paired.update({k: v.to(device) for k, v in train_late_fusion_module.labels(ids).items()})
    base = [observation_cache_module.read(old, k) for k in ("real", "extra")] + [
        observation_cache_module.read(previous, "real")
    ]
    extra = observation_cache_module.read(cache, "training")
    output.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        real = train_late_fusion_module.join(
            base + ([] if arm == "control" else [extra]), ("planes", "truth"), device
        )
        net = metric_encoder_module.load(parent)
        start = time.monotonic()
        train_metric_encoder_module.fit(
            net, paired, real, steps, device, seed, metric=metric if arm == "metric" else None
        )
        meta = dict(
            schema=metric_encoder_module.SCHEMA,
            generation=41,
            arm=arm,
            private=True,
            redistribution="deny",
            weight_release="deny",
            size="large",
            vocab=channel_edits_module.VOCAB,
            actions=channel_edits_module.ACTIONS,
            hashes=hashes,
            seed=seed,
            steps=steps,
            paired=len(ids),
            real_views=len(real["truth"]),
            seconds=time.monotonic() - start,
            device=device,
        )
        torch.save(dict(meta, weights=net.state_dict()), output / (arm + ".pt"))
        adapters_module.save(output / (arm + ".json"), meta)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("build")
    b.add_argument("--output", type=Path, required=True)
    for k, n in dict(train=256, test=64, workers=2).items():
        b.add_argument("--" + k, type=int, default=n)
    for mode, keys in (
        ("prepare", "dataset paired views joint earlier extra external prior new batch"),
        ("train", "cache"),
    ):
        a = sub.add_parser(mode)
        for k in ("old previous parent output " + keys).split():
            a.add_argument("--" + k, type=Path, required=True)
        a.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a.add_argument("--steps", type=int, default=300)
    a.add_argument("--seed", type=int, required=True)
    args = vars(p.parse_args())
    mode = args.pop("mode")
    if mode == "build":
        metric_examples_module.build(**args, starts=START)
    else:
        {"prepare": prepare, "train": train}[mode](**args)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "ev": "metric_scores_module",
        "fit": "train_metric_encoder_module",
        "data": "metric_examples_module",
        "c": "observation_cache_module",
        "m": "metric_encoder_module",
    },
)
