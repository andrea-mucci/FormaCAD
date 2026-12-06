"""Adapt channel instructions while preserving the Gen-35 reconstruction weights."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import joint30 as j, joint30_train as base, multi29 as m, organic28, tools34
from .organic16_mesh import check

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
    return {tuple(m.tokens(s)) for group in groups for s in group}


def curriculum():
    held = (
        phrases(base.CAL)
        | phrases(base.NOVEL)
        | phrases(TRANSFER)
        | {tuple(m.tokens(s)) for s in m.SHIFT}
    )
    check(not held.intersection(phrases(base.TRAIN)), "overlapping original wording")
    groups = [set(g) for g in base.TRAIN]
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
    out = tuple(tuple(sorted(s for s in g if tuple(m.tokens(s)) not in held)) for g in groups)
    check(len(phrases(out)) == sum(map(len, out)), "conflicting wording")
    base.language(out)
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
    tables = [base.language((group,))[0].to(device) for group in groups]
    for _ in range(updates):
        # Equal representation for all five intents, independently paired with shapes.
        words = torch.cat([x[torch.randint(len(x), (8,))] for x in tables])
        labels = torch.arange(5, device=device).repeat_interleave(8)
        logits = net(obs[torch.randint(len(obs), (len(words),))], words)[0]
        loss = F.cross_entropy(logits, labels)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        schedule.step()
    return net.cpu().eval()


def generated(start, count):
    rows = []
    for i in range(start, start + count):
        recipe = organic28.design(i)
        _, arrays = organic28.sample(recipe)
        rows.append((j.observe(arrays)[0].numpy(), recipe))
    return rows


def validate(splits):
    seen = set()
    for rows in splits.values():
        for x, r in rows:
            key = tools34.encode(r)
            check(key not in seen, "duplicate recipe")
            check(x.shape == (j.NOBS, j.WIDTH) and np.isfinite(x).all(), "invalid observation")
            seen.add(key)


def estimated_state(data, temp, threshold):
    """Count proposals whose inferred starting and final channel states are both exact."""
    logits, actions, true, estimates = data
    n = len(true) // len(estimates)
    correct = wrong = 0
    for i, (row, a, src) in enumerate(zip(logits, actions, true, strict=True)):
        draft = estimates[i // n]
        choice = j.decide(row, draft, temp, threshold)
        if choice["status"] == "ask":
            continue
        if all(src[k] == draft[k] for k in ("channels", "through")) and choice[
            "predicted_through"
        ] == base.truth(a, src):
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
        original, arrays = organic28.sample(source)
        for action in (2, 3) if opening else (3, 2):
            instruction = TRANSFER[action][i % len(TRANSFER[action])]
            proposal = j.predict(bundle, arrays, instruction, current)
            if proposal["status"] != "proposal":
                counts["asked"] += 1
                break
            value = proposal["predicted_through"]
            if value != base.truth(action, current):
                counts["wrong"] += 1
                break
            current = dict(current, through=value)
            meta, arrays = organic28.sample(current)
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
    tools34.save(
        output / "language.json", dict(actions=m.ACTIONS, train=groups, cal=base.CAL, test=TRANSFER)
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
        training_hash=tools34.digest(output / "training.jsonl"),
        language_hash=tools34.digest(output / "language.json"),
        runs=[],
    )
    verified = set()
    for seed in seeds:
        path = prior / f"scaled-2048-{seed}.pt"
        net = adapt(j.load(path)[0], rows, groups, seed, updates, device)
        t, h = base.calibrate(*base.infer(net, splits["cal"], base.CAL)[:3])
        out = output / f"edit-{seed}.pt"
        with out.open("xb") as f:
            torch.save(
                dict(
                    schema=j.SCHEMA,
                    size=net.size,
                    vocab=m.VOCAB,
                    actions=m.ACTIONS,
                    weights=net.state_dict(),
                    temperature=t,
                    threshold=h,
                    source=tools34.digest(path),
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
            model, temp, threshold = j.load(file)
            result = dict(
                seed=seed,
                version=version,
                sha256=tools34.digest(file),
                temperature=temp,
                threshold=threshold,
                **counts,
            )
            if version == "baseline":
                result["adapted"] = 0
            for name, suite in [("transfer", TRANSFER), ("legacy", base.NOVEL)]:
                data = base.infer(model, splits["test"], suite)
                if expected is None:
                    expected = data[3]
                    geometry = base.geometry(splits["test"], expected)
                check(data[3] == expected, "geometry changed during adaptation")
                result[name] = dict(
                    reviewed_source=base.score(*data[:3], temp, threshold, verified),
                    estimated_state=estimated_state(data, temp, threshold),
                )
            result["geometry"] = geometry
            report["runs"].append(result)
            print(json.dumps(result), flush=True)
    report["distinct_mesh_rebuilds"] = len(verified)
    tools34.save(output / "summary.json", report)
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
        len({tools34.digest(path) for path in weights}) == len(weights) >= 2,
        "need distinct checkpoints",
    )
    bundles = [j.load(path) for path in weights]

    def propose(source, r):
        return agree([j.predict(bundle, source, instruction, r) for bundle in bundles])

    return m.validated_edit(record, arrays, output, step, propose)


def compare_consensus(rows, prior, output, seeds, *, suite=TRANSFER, filename="consensus.json"):
    """Agreement policy on reviewed source recipes."""
    results = {}
    for name, paths in [
        ("baseline", [prior / f"scaled-2048-{seed}.pt" for seed in seeds]),
        ("adapted", [output / f"edit-{seed}.pt" for seed in seeds]),
    ]:
        votes = []
        for path in paths:
            net, t, h = j.load(path)
            logits, actions, recipes, _ = base.infer(net, rows, suite)
            votes.append([j.decide(row, r, t, h) for row, r in zip(logits, recipes, strict=True)])
        counts = dict(correct_edits=0, wrong_edits=0, correct_questions=0, missed_edits=0)
        by_intent = {action: dict.fromkeys(counts, 0) for action in m.ACTIONS}
        for group, a, r in zip(zip(*votes, strict=True), actions, recipes, strict=True):
            decision = agree(group)
            wanted = base.truth(a, r)
            if decision["status"] == "ask":
                outcome = "correct_questions" if wanted == m.ASK else "missed_edits"
            else:
                outcome = (
                    "correct_edits" if decision["predicted_through"] == wanted else "wrong_edits"
                )
            counts[outcome] += 1
            by_intent[m.ACTIONS[int(a)]][outcome] += 1
        results[name] = dict(**counts, by_intent=by_intent)
    tools34.save(output / filename, results)
    return results


def confirm(splits, prior, output, seeds):
    held = phrases(CONFIRM)
    check(
        len(held) == 30
        and held.isdisjoint(
            phrases(curriculum())
            | phrases(base.CAL)
            | phrases(base.NOVEL)
            | phrases(TRANSFER)
            | {tuple(m.tokens(s)) for s in m.SHIFT}
        ),
        "confirmation wording overlaps",
    )
    base.language(CONFIRM)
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
                    sha256=tools34.digest(path),
                    **roundtrips(j.load(path), rows),
                )
            )
    tools34.save(output / "roundtrips.json", results)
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
    splits = base.dataset(args.root, 2048, 64, 64)
    splits.update(new=generated(3800000, 256), test=generated(3900000, 64))
    study(splits, args.prior, args.output, args.seeds, args.updates, args.device)


if __name__ == "__main__":
    main()
