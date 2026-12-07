"""Jointly tune reconstruction, language and the resulting channel state."""

import formacad.data.fluted as fluted_module
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

import formacad.solvers.parametric_edits as parametric_edits_module
import formacad.models.channel_encoder as channel_encoder_module
import formacad.models.train_channel_encoder as train_channel_encoder_module
import formacad.data.intent_examples as intent_examples_module
import formacad.models.channel_edits as channel_edits_module
import formacad.inspect.adapters as adapters_module
from formacad.data.mesh_io import check

SCHEMA = "formacad.joint37.v1"
# Retired from evaluation. Kept for byte-compatible replay of historical studies.
LEGACY_REPLAY = (
    (
        "make every blind passage go through",
        "drill through all blind channels",
        "open every blind bore all the way through",
        "drill every blind well through",
    ),
    (
        "seal all the open channels",
        "add a floor to every open passage",
        "make every open well blind",
        "close all the open channels",
    ),
    (
        "drill through one more blind passage",
        "open one blind channel all the way through",
        "make one more blind well go through",
        "remove the next bore floor",
    ),
    (
        "close one more open passage",
        "add a floor to the last through well",
        "seal one more open channel",
        "make the last open passage blind",
    ),
    (
        "adjust one more open well",
        "change every blind channel",
        "alter the last through passage",
        "edit all the blind channels",
    ),
)


def curriculum():
    groups = [set(g) for g in parametric_edits_module.curriculum()]
    prior = (
        train_channel_encoder_module.CAL,
        train_channel_encoder_module.NOVEL,
        parametric_edits_module.TRANSFER,
        parametric_edits_module.CONFIRM,
        (channel_edits_module.SHIFT,),
    )
    reserved = set().union(*(parametric_edits_module.phrases(g) for g in prior))
    check(
        parametric_edits_module.phrases(LEGACY_REPLAY).isdisjoint(
            reserved | parametric_edits_module.phrases(groups)
        ),
        "overlapping test wording",
    )
    reserved.update(parametric_edits_module.phrases(LEGACY_REPLAY))
    for noun in ("well", "channel", "passage", "bore"):
        for scope, last, op in (
            ("every", "every", 0),
            ("one", "one", 2),
            ("one more", "one more", 2),
            ("the next", "the last", 2),
        ):
            a, b = f"{scope} blind {noun}", f"{last} open {noun}"
            groups[op].update(
                (
                    f"make {a} go through",
                    f"drill through {a}",
                    f"open {a} all the way through",
                    f"remove {scope} {noun} floor",
                )
            )
            groups[op + 1].update(
                (f"make {b} blind", f"seal {b}", f"close {b}", f"add a floor to {b}")
            )
            groups[4].update((f"adjust {a}", f"alter {b}", f"change {a}", f"edit {b}"))
    groups[0].update(
        (
            "open all blind channels",
            "make all the blind channels go through",
            "drill all blind channels through",
        )
    )
    groups[1].update(
        ("close all open channels", "seal all open channels", "make all open channels blind")
    )
    groups[4].update(
        ("change all open channels", "edit all blind channels", "adjust all blind channels")
    )
    train = tuple(
        tuple(sorted(s for s in g if tuple(channel_edits_module.tokens(s)) not in reserved))
        for g in groups
    )
    for g in (train, LEGACY_REPLAY):
        train_channel_encoder_module.language(g)
        check(len(parametric_edits_module.phrases(g)) == sum(map(len, g)), "duplicate wording")
    return train


def read(root):
    out = {}
    seen = set()
    for split in ("train", "cal", "test"):
        with np.load(root / f"{split}.npz", allow_pickle=False) as z:
            ids = z["indices"].tolist()
            recipes = json.loads(z["recipes"].item())
            check(recipes and recipes == [fluted_module.design(i) for i in ids], "invalid recipes")
            h = z["hashes"].tolist()
            check(len(set(h)) == len(recipes) == len(h) and seen.isdisjoint(h), "duplicate mesh")
            seen.update(h)
            out[split] = {
                mode: list(zip(z[mode], recipes, strict=True)) for mode in ("clean", "partial")
            }
    expected = intent_examples_module.indices(
        len(out["train"]["clean"]) - 2304, len(out["test"]["clean"])
    )
    for split, ids in expected.items():
        check(
            [r for _, r in out[split]["clean"]] == [fluted_module.design(i) for i in ids],
            "wrong split",
        )
    for mode in ("clean", "partial"):
        parametric_edits_module.validate({k: v[mode] for k, v in out.items()})
    return out


def legacy(rows):
    x = np.stack([a for a, _ in rows])
    x[:, 0, 8:] = 0
    return list(zip(x, [r for _, r in rows], strict=True))


def effects(device):
    return torch.tensor(
        [
            [channel_edits_module.target(a, *s) for a in range(5)]
            for s in channel_encoder_module.STATES
        ],
        device=device,
    )


def result_loss(intent, state, actions, states, table):
    # Marginalize over every state and intent pair with the correct resulting count or question.
    logp = state.log_softmax(1)[:, :, None] + intent.log_softmax(1)[:, None, :]
    match = table[None] == table[states, actions][:, None, None]
    return -logp.masked_fill(~match, -torch.inf).logsumexp((1, 2)).mean()


def fit(net, train, seed, updates, device, *, modes=("clean", "partial")):
    check(updates > 0, "empty schedule")
    torch.manual_seed(seed)
    net.requires_grad_(True).train().to(device)
    with torch.no_grad():
        # These columns also encode camera pixels in other tokens. Preserve their initialization.
        obs = torch.tensor(np.stack([[x for x, _ in train[k]] for k in modes]), device=device)
    recipes = [r for _, r in train[modes[0]]]
    states = torch.tensor(
        [channel_encoder_module.STATES.index((r["channels"], r["through"])) for r in recipes],
        device=device,
    )
    lobes = torch.tensor([r["lobes"] - 3 for r in recipes], device=device)
    params = torch.tensor([channel_encoder_module.continuous(r) for r in recipes], device=device)
    groups = [train_channel_encoder_module.language((g,))[0].to(device) for g in curriculum()]
    actions = torch.arange(5, device=device).repeat_interleave(8)
    table = effects(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
    for step in range(updates):
        idx = torch.randint(len(recipes), (40,))
        words = torch.cat([g[torch.randint(len(g), (8,))] for g in groups])
        x = obs[torch.randint(len(modes), (40,)), idx]
        a, s, lobe, p = net(x, words)
        loss = (
            functional.cross_entropy(a, actions)
            + functional.cross_entropy(s, states[idx])
            + 0.5 * functional.cross_entropy(lobe, lobes[idx])
            + 14 * functional.mse_loss(p, params[idx])
            + 0.4 * result_loss(a, s, actions, states[idx], table)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (step + 1) % 200 == 0:
            print(seed, step + 1, float(loss.detach()), flush=True)
    return net.cpu().eval()


def load(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    check(
        obj["schema"] == SCHEMA
        and obj["vocab"] == channel_edits_module.VOCAB
        and tuple(obj["actions"]) == channel_edits_module.ACTIONS,
        "incompatible checkpoint",
    )
    t, h = obj["temperature"], obj["threshold"]
    check(0.1 <= t <= 10 and 0 <= h <= 1.01, "invalid calibration")
    net = channel_encoder_module.Joint(obj["size"])
    net.load_state_dict(obj["weights"])
    check(all(torch.isfinite(p).all() for p in net.parameters()), "nonfinite checkpoint")
    return net.eval(), t, h


def study(root, prior, output, seeds, updates, device):
    check(len(set(seeds)) == len(seeds) > 0, "expected distinct seeds")
    splits = read(root)
    output.mkdir(parents=True, exist_ok=False)
    language = output / "language.json"
    adapters_module.save(
        language, dict(train=curriculum(), cal=train_channel_encoder_module.CAL, test=LEGACY_REPLAY)
    )
    hashes = {k: adapters_module.digest(root / f"{k}.npz") for k in splits}
    report = dict(
        shapes={k: len(v["clean"]) for k, v in splits.items()},
        phrases=sum(map(len, curriculum())),
        hashes=hashes,
        device=device,
        torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        updates=updates,
        fit_seconds={},
        runs=[],
    )
    for seed in seeds:
        path = prior / f"edit-{seed}.pt"
        start = time.monotonic()
        net = fit(channel_encoder_module.load(path)[0], splits["train"], seed, updates, device)
        report["fit_seconds"][str(seed)] = time.monotonic() - start
        t, h = train_channel_encoder_module.calibrate(
            *train_channel_encoder_module.infer(
                net,
                splits["cal"]["clean"] + splits["cal"]["partial"],
                train_channel_encoder_module.CAL,
            )[:3]
        )
        with (output / f"joint-{seed}.pt").open("xb") as f:
            torch.save(
                dict(
                    schema=SCHEMA,
                    size=net.size,
                    vocab=channel_edits_module.VOCAB,
                    actions=channel_edits_module.ACTIONS,
                    weights=net.state_dict(),
                    temperature=t,
                    threshold=h,
                    source=adapters_module.digest(path),
                    data=hashes,
                    language=adapters_module.digest(language),
                    seed=seed,
                    updates=updates,
                ),
                f,
            )
    verified = set()
    for seed in seeds:
        for version, bundle in (
            ("36", channel_encoder_module.load(prior / f"edit-{seed}.pt")),
            ("37", load(output / f"joint-{seed}.pt")),
        ):
            net, t, h = bundle
            for mode, rows in splits["test"].items():
                if version == "36":
                    rows = legacy(rows)
                pred = train_channel_encoder_module.infer(net, rows, LEGACY_REPLAY)
                result = dict(
                    seed=seed,
                    version=version,
                    mode=mode,
                    parameters=sum(p.numel() for p in net.parameters()),
                    temperature=t,
                    threshold=h,
                    reviewed=train_channel_encoder_module.score(*pred[:3], t, h, verified),
                    inferred=parametric_edits_module.estimated_state(pred, t, h),
                    geometry=train_channel_encoder_module.geometry(rows, pred[-1]),
                )
                adapters_module.save(output / f"{version}-{seed}-{mode}.json", result)
                print(result, flush=True)
                report["runs"].append(result)
    report["verified_reviewed_recipes"] = len(verified)
    adapters_module.save(output / "summary.json", report)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    parser.add_argument("--updates", type=int, default=2200)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    study(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "TEST": "LEGACY_REPLAY",  # Historical callers only.
        "F": "functional",
        "e": "parametric_edits_module",
        "j": "channel_encoder_module",
        "base": "train_channel_encoder_module",
        "data": "intent_examples_module",
        "m": "channel_edits_module",
        "tools34": "adapters_module",
    },
)
