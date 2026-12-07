"""Train, calibrate and compare joint recipe and instruction transformers."""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

import formacad.models.channel_encoder as channel_encoder_module
import formacad.models.channel_edits as channel_edits_module
import formacad.data.fluted as fluted_module
from formacad.data.mesh_io import check

EXTRA = (
    ("open every channel", "open all the bottom openings", "drill through every well"),
    ("close every bore", "seal every opening", "add a floor to all channels"),
    ("open one more well", "remove one more floor", "drill through the next channel"),
    ("close one more passage", "seal one through bore", "add a floor to one channel"),
    ("change a channel", "edit the openings", "adjust the well"),
)
TRAIN = tuple(a + b for a, b in zip(channel_edits_module.TRAIN, EXTRA))
CAL = (
    ("open all the openings", "remove every well floor", "make every bore go through"),
    ("close all the openings", "seal every channel", "make all channels blind"),
    ("open the next well", "drill one more channel through", "remove a floor"),
    ("close one passage", "seal the last bore", "make one through bore blind"),
    ("edit the channel", "change the part", "adjust the openings"),
)
NOVEL = (
    ("drill every channel all the way through", "remove every channel floor"),
    ("add a floor to every well", "make every passage blind"),
    ("make one more bore go through", "open one blind well"),
    ("seal one bottom opening", "close the last through bore"),
    ("alter a well", "edit a passage"),
)


def dataset(root, count, test, cal):
    check(
        36 <= count < 2900000 and 1 <= test < 100000 and 1 <= cal < 100000, "invalid split counts"
    )
    seen = set()

    def item(r, meta, arrays):
        key = meta["normalized_sha256"]
        check(key not in seen, "repeated normalized mesh")
        seen.add(key)
        return channel_encoder_module.features(
            arrays, channel_encoder_module.oblique(arrays["triangles_mm"])
        ), r

    lines = (root / "index.jsonl").read_text().splitlines()
    check(len(lines) >= count, "insufficient records")
    splits = {"train": []}
    for i, line in enumerate(lines[:count]):
        row = json.loads(line)
        check(
            row["split"] == "train"
            and row["origin"] == "synthetic"
            and row["recipe"] == fluted_module.design(i)
            and row["folder"] == f"shape-{i:06}",
            "unexpected record",
        )
        path = root / row["folder"] / "observations.npz"
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"],
            "changed training payload",
        )
        with np.load(path, allow_pickle=False) as arrays:
            splits["train"].append(item(row["recipe"], row["mesh"], arrays))
    for name, start, n in [
        ("cal", 3100000, cal),
        ("familiar", 2900000, test),
        ("more_flutes", 3000000, test),
        ("novel", 3200000, test),
    ]:
        rows = []
        for i in range(n):
            r = fluted_module.design(start + i)
            if name in ("more_flutes", "novel"):
                r["lobes"] = 9 + i % 2
            rows.append(item(r, *fluted_module.sample(r)))
        splits[name] = rows
    return splits


def language(groups):
    pairs = [(channel_edits_module.tokens(s), a) for a, group in enumerate(groups) for s in group]
    check(all(1 not in t for t, _ in pairs), "unknown benchmark token")
    return torch.tensor([t for t, _ in pairs]), torch.tensor([a for _, a in pairs])


def trainer_for(device):
    check(device in ("cpu", "cuda"), "expected cpu or cuda")
    check(device != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    return partial(fit, device=device)


def fit(rows, size, seed, updates, *, device="cpu"):
    check(updates > 0, "empty schedule")
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    net = channel_encoder_module.Joint(size).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001 if size == "small" else 0.00045)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
    x = torch.from_numpy(np.stack([a for a, r in rows]))
    state = torch.tensor(
        [channel_encoder_module.STATES.index((r["channels"], r["through"])) for a, r in rows]
    )
    lobes = torch.tensor([r["lobes"] - 3 for a, r in rows])
    params = torch.tensor([channel_encoder_module.continuous(r) for a, r in rows])
    words, actions = language(TRAIN)
    for step in range(updates):
        i = torch.randint(len(rows), (32,), generator=rng)
        k = torch.randint(len(words), (32,), generator=rng)
        obs = x[i]
        # Camera dropout makes the missing-oblique comparison an in-distribution input.
        obs[torch.rand(32, generator=rng) < 0.15, 8:] = 0
        # Keep the original CPU sampling stream and transfer only this batch.
        a, s, lobe_scores, p = net(obs.to(device), words[k].to(device))
        loss = (
            functional.cross_entropy(a, actions[k].to(device))
            + functional.cross_entropy(s, state[i].to(device))
            + 0.35 * functional.cross_entropy(lobe_scores, lobes[i].to(device))
            + 8 * functional.mse_loss(p, params[i].to(device))
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
        if (step + 1) % 100 == 0:
            print(size, seed, step + 1, float(loss.detach()), flush=True)
    return net.cpu().eval()


@torch.inference_mode()
def infer(net, rows, groups, hide=False):
    x = torch.from_numpy(np.stack([a for a, r in rows]))
    if hide:
        x[:, 8:] = 0
    words, actions = language(groups)
    obs = x.repeat_interleave(len(words), dim=0)
    text = words.repeat(len(rows), 1)
    outputs = [net(u, v) for u, v in zip(obs.split(64), text.split(64))]
    logits, s, lobe_scores, p = [torch.cat(b) for b in zip(*outputs)]
    estimates = [
        channel_encoder_module.recipe(int(state), int(lobes), params.numpy())
        for state, lobes, params in zip(
            s.argmax(1)[:: len(words)], lobe_scores.argmax(1)[:: len(words)], p[:: len(words)]
        )
    ]
    return logits, actions.repeat(len(rows)), [r for _, r in rows for _ in words], estimates


def truth(a, r):
    return channel_edits_module.target(int(a), r["channels"], r["through"])


def calibrate(logits, labels, recipes):
    """Temperature by intent NLL, then abstain above every observed wrong proposal."""
    t = min(
        (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0),
        key=lambda t: float(functional.cross_entropy(logits / t, labels)),
    )
    threshold = 0.8
    for row, a, r in zip(logits, labels, recipes, strict=True):
        _, v, confidence = channel_encoder_module.distribution(row, r, t)
        if v != channel_edits_module.ASK and v != truth(a, r):
            threshold = max(threshold, confidence + 1e-8)
    return t, threshold


def score(logits, labels, recipes, temp, threshold, verified):
    from formacad.data.mesh_io import inspect

    c = dict(correct_edits=0, wrong_edits=0, correct_questions=0, missed_edits=0)
    for row, a, r in zip(logits, labels, recipes, strict=True):
        wanted = truth(a, r)
        proposal = channel_encoder_module.decide(row, r, temp, threshold)
        if proposal["status"] == "ask":
            c["correct_questions" if wanted == channel_edits_module.ASK else "missed_edits"] += 1
            continue
        value = proposal["predicted_through"]
        revised = dict(r, through=value)
        key = json.dumps(revised, sort_keys=True)
        if key not in verified:
            meta = inspect(fluted_module.mesh(revised))[0]
            check(2 * meta["vertices"] - meta["faces"] == 4 - 4 * value, "bad edited topology")
            verified.add(key)
        c["correct_edits" if value == wanted else "wrong_edits"] += 1
    return dict(
        trials=len(labels),
        action_correct=int((logits.argmax(1) == labels).sum()),
        intent_nll=float(functional.cross_entropy(logits / temp, labels)),
        **c,
    )


def geometry(rows, estimates):
    from formacad.cli.field_generation import raster
    from formacad.data.mesh_io import inspect

    scores = []
    for (_, r), guess in zip(rows, estimates, strict=True):
        a, b = fluted_module.mesh(r), fluted_module.mesh(guess)
        meta = inspect(b)[0]
        check(
            2 * meta["vertices"] - meta["faces"] == 4 - 4 * guess["through"],
            "bad reconstructed topology",
        )
        lo = np.minimum(a.min((0, 1)), b.min((0, 1)))
        hi = np.maximum(a.max((0, 1)), b.max((0, 1)))
        x, y = [raster(tri, (lo + hi) / 2, (hi - lo).max() * 1.01, 48) for tri in (a, b)]
        scores.append(
            [
                np.sum(x & y) / np.sum(x | y),
                all(r[k] == guess[k] for k in ("channels", "through")),
                r["lobes"] == guess["lobes"],
                abs(r["radius_mm"] - guess["radius_mm"]),
                abs(r["height_mm"] - guess["height_mm"]),
            ]
        )
    return dict(
        shapes=len(scores),
        **dict(
            zip(
                (
                    "iou48",
                    "channel_state_accuracy",
                    "lobe_accuracy",
                    "radius_mae_mm",
                    "height_mae_mm",
                ),
                np.mean(scores, axis=0).tolist(),
            )
        ),
    )


def evaluate(net, splits, output, seed, verified):
    temp, threshold = calibrate(*infer(net, splits["cal"], CAL)[:3])
    path = output / f"{net.size}-{seed}.pt"
    torch.save(
        dict(
            schema=channel_encoder_module.SCHEMA,
            size=net.size,
            vocab=channel_edits_module.VOCAB,
            actions=channel_edits_module.ACTIONS,
            weights=net.state_dict(),
            temperature=temp,
            threshold=threshold,
        ),
        path,
    )
    net, temp, threshold = channel_encoder_module.load(path)
    report = dict(
        seed=seed,
        size=net.size,
        parameters=sum(p.numel() for p in net.parameters()),
        temperature=temp,
        threshold=threshold,
        geometry={},
        edits={},
    )
    for name in ("familiar", "more_flutes", "novel"):
        rows = splits[name]
        suites = (
            {"novel": NOVEL}
            if name == "novel"
            else {
                "seen": tuple((group[0],) for group in channel_edits_module.TRAIN),
                "reworded": tuple((s,) for s in channel_edits_module.SHIFT),
            }
        )
        for suffix, groups in suites.items():
            data = infer(net, rows, groups)
            key = name + "_" + suffix if name != suffix else name
            report["edits"][key] = {
                k: score(*data[:3], t, h, verified)
                for k, t, h in (("raw", 1.0, 0.0), ("calibrated", temp, threshold))
            }
            if name not in report["geometry"]:
                hidden = infer(net, rows, groups, True)
                report["geometry"][name] = dict(
                    full=geometry(rows, data[3]), without_oblique=geometry(rows, hidden[3])
                )
        print(net.size, seed, name, report["edits"][key]["calibrated"], flush=True)
    return report


def benchmark(splits, output, seeds, updates, trainer=fit, sizes=None):
    check(len(set(seeds)) == len(seeds) > 0, "need distinct seeds")
    output.mkdir(parents=True)
    report = dict(
        shapes={name: len(rows) for name, rows in splits.items()},
        updates=updates,
        batch=32,
        fits=[],
    )
    verified = set()
    for seed in seeds:
        for size in channel_encoder_module.SIZES if sizes is None else sizes:
            net = trainer(splits["train"], size, seed, updates)
            report["fits"].append(evaluate(net, splits, output, seed, verified))
            report["distinct_edit_rebuilds"] = len(verified)
            (output / "summary.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=1024)
    parser.add_argument("--test", type=int, default=64)
    parser.add_argument("--cal", type=int, default=64)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="training device")
    args = parser.parse_args()
    trainer = trainer_for(args.device)
    benchmark(
        dataset(args.root, args.train, args.test, args.cal),
        args.output,
        args.seeds,
        args.updates,
        trainer=trainer,
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "j": "channel_encoder_module",
        "m": "channel_edits_module",
        "organic28": "fluted_module",
    },
)
