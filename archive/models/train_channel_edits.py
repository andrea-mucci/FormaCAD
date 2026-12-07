"""Matched compact and large experiments with crossed language and shape shifts."""

from collections import Counter
import hashlib
import json
import numpy as np
import torch

import formacad.models.channel_edits as channel_edits_module
import formacad.data.fluted as fluted_module
from formacad.data.mesh_io import check, inspect


def dataset(root, count, test):
    check(count >= 36 and test >= 1, "need at least one complete training cycle and test shape")
    seen = set()

    def item(meta, recipe, arrays):
        key = meta["normalized_sha256"]
        check(key not in seen, "repeated normalized mesh")
        seen.add(key)
        return channel_edits_module.features(arrays), recipe

    train = []
    lines = (root / "index.jsonl").read_text().splitlines()
    check(len(lines) >= count, "insufficient training records")
    for i, line in enumerate(lines[:count]):
        r = json.loads(line)
        check(
            r["split"] == "train"
            and r["origin"] == "synthetic"
            and r["recipe"] == fluted_module.design(i)
            and r["folder"] == f"shape-{i:06}",
            "unexpected training record",
        )
        path = root / r["folder"] / "observations.npz"
        check(
            hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"], "changed training payload"
        )
        with np.load(path, allow_pickle=False) as arrays:
            train.append(item(r["mesh"], r["recipe"], arrays))
    suites = {}
    for k, name in enumerate(("familiar", "more_flutes")):
        rows = []
        for i in range(test):
            recipe = fluted_module.design(2900000 + k * 100000 + i)
            if k:
                recipe["lobes"] = 9 + i % 2
            meta, arrays = fluted_module.sample(recipe)
            rows.append(item(meta, recipe, arrays))
        suites[name] = rows
    return train, suites


def examples(rows, phrases):
    x, t, y, recipes, texts = [], [], [], [], []
    for obs, r in rows:
        n, g = r["channels"], r["through"]
        for action, group in enumerate(phrases):
            for s in group:
                x.append(obs)
                t.append(channel_edits_module.tokens(s))
                y.append([action, channel_edits_module.target(action, n, g), n, g])
                recipes.append(r)
                texts.append(s)
    return torch.from_numpy(np.stack(x)), torch.tensor(t), torch.tensor(y), recipes, texts


def fit(data, size, seed, updates):
    check(updates > 0, "empty training schedule")
    x, t, y = data[:3]
    torch.manual_seed(seed)
    net = channel_edits_module.Editor(size)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002 if size == "compact" else 0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
    rng = torch.Generator().manual_seed(seed + 1)
    for _ in range(updates):
        idx = torch.randint(len(y), (64,), generator=rng)
        scores = net(x[idx], t[idx])
        loss = sum(torch.nn.functional.cross_entropy(a, b) for a, b in zip(scores, y[idx].T))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
    return net.eval()


def nearest(s):
    def cosine(a, b):
        return len(a & b) / (len(a) * len(b)) ** 0.5

    scores = [
        max(
            cosine(set(channel_edits_module.words(s)), set(channel_edits_module.words(v)))
            for v in group
        )
        for group in channel_edits_module.TRAIN
    ]
    return scores.index(max(scores))


def control(data, source):
    x, _, _, recipes, texts = data
    result = []
    for obs, r, s in zip(x.numpy(), recipes, texts):
        a = nearest(s)
        n, g = r["channels"], r["through"]
        if not source:
            n = int(obs[2:, 0].sum())
            g = n - int((obs[2:, 6] >= 0.75).sum())
        result.append(
            [a, channel_edits_module.target(a, n, g) if n else channel_edits_module.ASK, n, g]
        )
    return np.asarray(result)


@torch.inference_mode()
def infer(net, data, hide=""):
    x, t = data[:2]
    if hide == "geometry":
        x = torch.zeros_like(x)
    elif hide == "text":
        t = torch.zeros_like(t)
    elif hide == "points":
        x = x.clone()
        x[:, 0] = 0
    return torch.cat(
        [
            torch.stack([s.argmax(-1) for s in net(u, v)], 1)
            for u, v in zip(x.split(128), t.split(128))
        ]
    ).numpy()


def score(data, pred, verified):
    _, _, y, recipes, _ = data
    check(pred.shape == tuple(y.shape), "prediction mismatch")
    y = y.numpy()
    c = Counter(dict(correct_edits=0, wrong_edits=0, correct_questions=0, missed_edits=0))
    for row, r, truth in zip(pred, recipes, y):
        out = channel_edits_module.decision(row, r)
        if out["status"] == "ask":
            c["correct_questions" if truth[1] == channel_edits_module.ASK else "missed_edits"] += 1
            continue
        edited = dict(r, through=int(row[1]))
        key = json.dumps(edited, sort_keys=True)
        if key not in verified:
            meta = inspect(fluted_module.mesh(edited))[0]
            check(
                2 * meta["vertices"] - meta["faces"] == 4 - 4 * edited["through"],
                "bad edited topology",
            )
            verified.add(key)
        c["correct_edits" if row[1] == truth[1] else "wrong_edits"] += 1
    return dict(
        trials=len(y),
        requested_edits=int((y[:, 1] != channel_edits_module.ASK).sum()),
        action=int((pred[:, 0] == y[:, 0]).sum()),
        raw_target=int((pred[:, 1] == y[:, 1]).sum()),
        before_counts=int((pred[:, 2:] == y[:, 2:]).all(1).sum()),
        **c,
    )


def benchmark(args):
    check(len(set(args.seeds)) == len(args.seeds), "duplicate seeds")
    out = args.output
    out.mkdir(parents=True)
    train, suites = dataset(args.root, args.train, args.test)
    training = examples(train, channel_edits_module.TRAIN)
    tests = {
        name + "_" + language: examples(rows, phrases)
        for name, rows in suites.items()
        for language, phrases in [
            ("seen", tuple((group[0],) for group in channel_edits_module.TRAIN)),
            ("reworded", tuple((s,) for s in channel_edits_module.SHIFT)),
        ]
    }
    verified = set()
    report = dict(
        training_shapes=args.train,
        test_shapes_per_family=args.test,
        updates=args.updates,
        batch=64,
        seeds=args.seeds,
        controls={},
        fits=[],
    )
    for name, data in tests.items():
        report["controls"][name] = {
            kind: score(data, control(data, kind == "recipe"), verified)
            for kind in ("observed", "recipe")
        }
    print("Controls complete", flush=True)
    for seed in args.seeds:
        for size in channel_edits_module.SIZES:
            model = fit(training, size, seed, args.updates)
            path = out / f"{size}-{seed}.pt"
            torch.save(
                dict(
                    schema=channel_edits_module.SCHEMA,
                    size=size,
                    vocab=channel_edits_module.VOCAB,
                    actions=channel_edits_module.ACTIONS,
                    weights=model.state_dict(),
                ),
                path,
            )
            model = channel_edits_module.load(path)
            fit_report = dict(
                seed=seed,
                size=size,
                parameters=sum(p.numel() for p in model.parameters()),
                scores={
                    name: {
                        hide or "full": score(data, infer(model, data, hide), verified)
                        for hide in ("", "geometry", "text", "points")
                    }
                    for name, data in tests.items()
                },
            )
            report["fits"].append(fit_report)
            report["distinct_mesh_rebuilds"] = len(verified)
            (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            print(seed, size, fit_report["scores"]["more_flutes_reworded"]["full"], flush=True)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"m": "channel_edits_module", "organic28": "fluted_module"}
)
