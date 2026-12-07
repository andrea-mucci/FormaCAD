"""Adapt channel instructions while preserving the Gen-35 reconstruction weights."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

import formacad.models.channel_encoder as channel_encoder_module
import formacad.models.train_channel_encoder as train_channel_encoder_module
import formacad.models.channel_edits as channel_edits_module
import formacad.data.fluted as fluted_module
import formacad.inspect.adapters as adapters_module
from formacad.data.mesh_io import check

# Fixed before training. The last group deliberately lacks an actionable change.
TRANSFER = (
    (
        "open every passage all the way through",
        "drill all channels through",
        "make all the channels go through",
        "drill through all the channels",
    ),
    (
        "seal every through channel",
        "add a floor to every through well",
        "close all the through channels",
        "make every through bore blind",
    ),
    (
        "drill the next well all the way through",
        "make one blind channel go through",
        "open one more blind bore",
        "drill through one blind passage",
    ),
    (
        "make one more passage blind",
        "close the last open channel",
        "seal one more bottom opening",
        "add a floor to one through well",
    ),
    (
        "change one more channel",
        "adjust all the channels",
        "edit the last through bore",
        "alter every bottom opening",
    ),
)


# Locked after the exploratory agreement study, before generating confirmation outcomes.
CONFIRM = (
    (
        "drill through every blind bore",
        "make all channels go all the way through",
        "open every blind well all the way through",
        "drill all the way through every passage",
        "open all the blind channels",
        "remove every blind channel floor",
    ),
    (
        "make all the through channels blind",
        "seal every open passage",
        "add a floor to every open bore",
        "close every open well",
        "add a floor to all through channels",
        "seal all bottom openings",
    ),
    (
        "make the next blind bore go through",
        "drill through one more blind well",
        "open the next channel all the way through",
        "make one more blind passage go through",
        "remove one more channel floor",
        "drill one blind bore all the way through",
    ),
    (
        "seal the last open passage",
        "make the last open bore blind",
        "close one more open well",
        "add a floor to the last open channel",
        "seal one open bore",
        "make one through passage blind",
    ),
    (
        "adjust the next blind channel",
        "edit all the through channels",
        "change the last open passage",
        "alter one more bottom opening",
        "adjust every open bore",
        "change one blind well",
    ),
)


def phrases(groups):
    return {tuple(channel_edits_module.tokens(s)) for group in groups for s in group}


def curriculum():
    held = (
        phrases(train_channel_encoder_module.CAL)
        | phrases(train_channel_encoder_module.NOVEL)
        | phrases(TRANSFER)
        | {tuple(channel_edits_module.tokens(s)) for s in channel_edits_module.SHIFT}
    )
    check(
        not held.intersection(phrases(train_channel_encoder_module.TRAIN)),
        "overlapping original wording",
    )
    groups = [set(g) for g in train_channel_encoder_module.TRAIN]
    for noun in ("well", "channel", "bore", "passage"):
        for scope, op, close in [
            ("every", 0, "every"),
            ("one more", 2, "one more"),
            ("the next", 2, "the last"),
            ("one", 2, "one"),
        ]:
            a, b = f"{scope} {noun}", f"{close} {noun}"
            groups[op].update(
                (
                    f"open {a}",
                    f"drill through {a}",
                    f"make {a} go through",
                    f"drill {a} all the way through",
                    f"open {scope} blind {noun}",
                )
            )
            groups[op + 1].update(
                (
                    f"close {b}",
                    f"seal {b}",
                    f"make {b} blind",
                    f"add a floor to {b}",
                    f"close {close} through {noun}",
                )
            )
            groups[4].update(
                (
                    f"edit {a}",
                    f"adjust {b}",
                    f"change {close} through {noun}",
                    f"alter {scope} blind {noun}",
                )
            )
    for scope, op in [("every", 0), ("one more", 2), ("one", 2)]:
        groups[op].add(f"remove {scope} floor")
        groups[op + 1].add(f"seal {scope} bottom opening")
    out = tuple(
        tuple(sorted(s for s in g if tuple(channel_edits_module.tokens(s)) not in held))
        for g in groups
    )
    check(len(phrases(out)) == sum(map(len, out)), "conflicting wording")
    train_channel_encoder_module.language(out)
    return out


def adapt(net, rows, groups, seed, updates, device):
    """Train only the embedding and intent projection. Geometry cannot see text."""
    check(updates > 0 and len(rows) > 0, "empty training schedule")
    torch.manual_seed(seed)
    net.requires_grad_(False)
    net.text.requires_grad_(True)
    net.action.requires_grad_(True)
    net.train().to(device)
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=0.006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
    obs = torch.from_numpy(np.stack([x for x, _ in rows])).to(device)
    tables = [train_channel_encoder_module.language((group,))[0].to(device) for group in groups]
    for _ in range(updates):
        # Equal representation for all five intents, independently paired with shapes.
        words = torch.cat([x[torch.randint(len(x), (8,))] for x in tables])
        labels = torch.arange(5, device=device).repeat_interleave(8)
        logits = net(obs[torch.randint(len(obs), (len(words),))], words)[0]
        loss = functional.cross_entropy(logits, labels)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
    return net.cpu().eval()


def generated(start, count):
    rows = []
    for i in range(start, start + count):
        recipe = fluted_module.design(i)
        _, arrays = fluted_module.sample(recipe)
        rows.append((channel_encoder_module.observe(arrays)[0].numpy(), recipe))
    return rows


def validate(splits):
    seen = set()
    for rows in splits.values():
        for x, r in rows:
            key = adapters_module.encode(r)
            check(key not in seen, "duplicate recipe")
            check(
                x.shape == (channel_encoder_module.NOBS, channel_encoder_module.WIDTH)
                and np.isfinite(x).all(),
                "invalid observation",
            )
            seen.add(key)


def estimated_state(data, temp, threshold):
    """Count proposals whose inferred starting and final channel states are both exact."""
    logits, actions, true, estimates = data
    n = len(true) // len(estimates)
    correct = wrong = 0
    for i, (row, a, src) in enumerate(zip(logits, actions, true, strict=True)):
        draft = estimates[i // n]
        choice = channel_encoder_module.decide(row, draft, temp, threshold)
        if choice["status"] == "ask":
            continue
        if all(src[k] == draft[k] for k in ("channels", "through")) and choice[
            "predicted_through"
        ] == train_channel_encoder_module.truth(a, src):
            correct += 1
        else:
            wrong += 1
    return dict(correct=correct, wrong=wrong, asks=len(true) - correct - wrong)


def roundtrips(bundle, rows):
    """Issue a feasible single change and its inverse on regenerated observations."""
    counts = dict(restored=0, wrong=0, asked=0)
    for i, (_, source) in enumerate(rows):
        # When every channel passes through, close one first.
        opening = source["through"] < source["channels"]
        current = source
        original, arrays = fluted_module.sample(source)
        for action in (2, 3) if opening else (3, 2):
            instruction = TRANSFER[action][i % len(TRANSFER[action])]
            proposal = channel_encoder_module.predict(bundle, arrays, instruction, current)
            if proposal["status"] != "proposal":
                counts["asked"] += 1
                break
            value = proposal["predicted_through"]
            if value != train_channel_encoder_module.truth(action, current):
                counts["wrong"] += 1
                break
            current = dict(current, through=value)
            meta, arrays = fluted_module.sample(current)
        else:
            check(
                current == source and meta["normalized_sha256"] == original["normalized_sha256"],
                "inverse edit failed to restore the source",
            )
            counts["restored"] += 1
    return counts


def study(splits, prior, output, seeds, updates, device):
    validate(splits)
    check(len(set(seeds)) == len(seeds) > 0, "need distinct seeds")
    groups = curriculum()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    adapters_module.save(
        output / "language.json",
        dict(
            actions=channel_edits_module.ACTIONS,
            train=groups,
            cal=train_channel_encoder_module.CAL,
            test=TRANSFER,
        ),
    )
    rows = splits["train"] + splits["new"]
    with (output / "training.jsonl").open("x") as f:
        for x, r in rows:
            f.write(json.dumps(dict(recipe=r, features=x.tolist())) + "\n")
    report = dict(
        train_shapes=len(rows),
        new_shapes=len(splits["new"]),
        cal_shapes=len(splits["cal"]),
        test_shapes=len(splits["test"]),
        phrases=list(map(len, groups)),
        updates=updates,
        device=device,
        torch=str(torch.__version__),
        training_hash=adapters_module.digest(output / "training.jsonl"),
        language_hash=adapters_module.digest(output / "language.json"),
        runs=[],
    )
    verified = set()
    for seed in seeds:
        path = prior / f"scaled-2048-{seed}.pt"
        net = adapt(channel_encoder_module.load(path)[0], rows, groups, seed, updates, device)
        t, h = train_channel_encoder_module.calibrate(
            *train_channel_encoder_module.infer(
                net, splits["cal"], train_channel_encoder_module.CAL
            )[:3]
        )
        out = output / f"edit-{seed}.pt"
        with out.open("xb") as f:
            torch.save(
                dict(
                    schema=channel_encoder_module.SCHEMA,
                    size=net.size,
                    vocab=channel_edits_module.VOCAB,
                    actions=channel_edits_module.ACTIONS,
                    weights=net.state_dict(),
                    temperature=t,
                    threshold=h,
                    source=adapters_module.digest(path),
                    training_hash=report["training_hash"],
                    language_hash=report["language_hash"],
                    seed=seed,
                    updates=updates,
                ),
                f,
            )
        counts = dict(
            parameters=sum(p.numel() for p in net.parameters()),
            adapted=sum(p.numel() for p in net.parameters() if p.requires_grad),
        )
        print(seed, counts, flush=True)
        expected = None
        for version, file in [("baseline", path), ("adapted", out)]:
            model, temp, threshold = channel_encoder_module.load(file)
            result = dict(
                seed=seed,
                version=version,
                sha256=adapters_module.digest(file),
                temperature=temp,
                threshold=threshold,
                **counts,
            )
            if version == "baseline":
                result["adapted"] = 0
            for name, suite in [
                ("transfer", TRANSFER),
                ("legacy", train_channel_encoder_module.NOVEL),
            ]:
                data = train_channel_encoder_module.infer(model, splits["test"], suite)
                if expected is None:
                    expected = data[3]
                    geometry = train_channel_encoder_module.geometry(splits["test"], expected)
                check(data[3] == expected, "geometry changed during adaptation")
                result[name] = dict(
                    reviewed_source=train_channel_encoder_module.score(
                        *data[:3], temp, threshold, verified
                    ),
                    estimated_state=estimated_state(data, temp, threshold),
                )
            result["geometry"] = geometry
            report["runs"].append(result)
            print(json.dumps(result), flush=True)
    report["distinct_mesh_rebuilds"] = len(verified)
    adapters_module.save(output / "summary.json", report)
    replay(splits["test"], prior, output, seeds)
    if len(seeds) >= 2:
        compare_consensus(splits["test"], prior, output, seeds)
        confirm(splits, prior, output, seeds)
    return report


def agree(proposals):
    check(len(proposals) >= 2, "need two or more votes")
    first = proposals[0]
    if all(
        p["status"] == "proposal"
        and p["action"] == first["action"]
        and p["predicted_through"] == first["predicted_through"]
        for p in proposals
    ):
        return dict(
            first,
            confidence=min(p["confidence"] for p in proposals),
            votes=len(proposals),
            review_required=True,
        )
    return dict(
        status="ask",
        reason="confirm the operation and intended through count",
        review_required=True,
    )


def consensus_edit(weights, record, arrays, instruction, output, step=False):
    """Only export a reviewed-source proposal when distinct checkpoints agree."""
    check(
        len({adapters_module.digest(path) for path in weights}) == len(weights) >= 2,
        "need distinct checkpoints",
    )
    bundles = [channel_encoder_module.load(path) for path in weights]

    def propose(source, r):
        return agree(
            [channel_encoder_module.predict(bundle, source, instruction, r) for bundle in bundles]
        )

    return channel_edits_module.validated_edit(record, arrays, output, step, propose)


def compare_consensus(rows, prior, output, seeds, *, suite=TRANSFER, filename="consensus.json"):
    """Agreement policy on reviewed source recipes."""
    results = {}
    for name, paths in [
        ("baseline", [prior / f"scaled-2048-{seed}.pt" for seed in seeds]),
        ("adapted", [output / f"edit-{seed}.pt" for seed in seeds]),
    ]:
        votes = []
        for path in paths:
            net, t, h = channel_encoder_module.load(path)
            logits, actions, recipes, _ = train_channel_encoder_module.infer(net, rows, suite)
            votes.append(
                [
                    channel_encoder_module.decide(row, r, t, h)
                    for row, r in zip(logits, recipes, strict=True)
                ]
            )
        counts = dict(correct_edits=0, wrong_edits=0, correct_questions=0, missed_edits=0)
        by_intent = {action: dict.fromkeys(counts, 0) for action in channel_edits_module.ACTIONS}
        for group, a, r in zip(zip(*votes, strict=True), actions, recipes, strict=True):
            decision = agree(group)
            wanted = train_channel_encoder_module.truth(a, r)
            if decision["status"] == "ask":
                outcome = (
                    "correct_questions" if wanted == channel_edits_module.ASK else "missed_edits"
                )
            else:
                outcome = (
                    "correct_edits" if decision["predicted_through"] == wanted else "wrong_edits"
                )
            counts[outcome] += 1
            by_intent[channel_edits_module.ACTIONS[int(a)]][outcome] += 1
        results[name] = dict(**counts, by_intent=by_intent)
    adapters_module.save(output / filename, results)
    return results


def confirm(splits, prior, output, seeds):
    held = phrases(CONFIRM)
    check(
        len(held) == 30
        and held.isdisjoint(
            phrases(curriculum())
            | phrases(train_channel_encoder_module.CAL)
            | phrases(train_channel_encoder_module.NOVEL)
            | phrases(TRANSFER)
            | {tuple(channel_edits_module.tokens(s)) for s in channel_edits_module.SHIFT}
        ),
        "confirmation wording overlaps",
    )
    train_channel_encoder_module.language(CONFIRM)
    rows = generated(4000000, 48)
    validate(dict(**splits, confirmation=rows))
    return compare_consensus(
        rows, prior, output, seeds, suite=CONFIRM, filename="confirmation.json"
    )


def replay(rows, prior, output, seeds):
    results = []
    for seed in seeds:
        for version, path in [
            ("baseline", prior / f"scaled-2048-{seed}.pt"),
            ("adapted", output / f"edit-{seed}.pt"),
        ]:
            results.append(
                dict(
                    seed=seed,
                    version=version,
                    sha256=adapters_module.digest(path),
                    **roundtrips(channel_encoder_module.load(path), rows),
                )
            )
    adapters_module.save(output / "roundtrips.json", results)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "prior", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    args = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    splits = train_channel_encoder_module.dataset(args.root, 2048, 64, 64)
    splits.update(new=generated(3800000, 256), test=generated(3900000, 64))
    study(splits, args.prior, args.output, args.seeds, args.updates, args.device)


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "j": "channel_encoder_module",
        "base": "train_channel_encoder_module",
        "m": "channel_edits_module",
        "organic28": "fluted_module",
        "tools34": "adapters_module",
    },
)
