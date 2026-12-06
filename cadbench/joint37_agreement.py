"""Replay reviewed-source agreement on Gen-36 and Gen-37 synthetic instructions."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import joint37 as q
from .organic16_mesh import check


def compare(bundles, rows, suite):
    votes = []
    check(len(bundles) >= 2, "agreement needs two models")
    for net, t, h in bundles:
        logits, actions, recipes, _ = q.base.infer(net, rows, suite)
        votes.append([q.j.decide(row, r, t, h) for row, r in zip(logits, recipes, strict=True)])
    counts = dict(correct_edits=0, wrong_edits=0, correct_questions=0, missed_edits=0)
    for group, a, r in zip(zip(*votes, strict=True), actions, recipes, strict=True):
        decision = q.e.agree(group)
        wanted = q.base.truth(a, r)
        if decision["status"] == "ask":
            outcome = "correct_questions" if wanted == q.m.ASK else "missed_edits"
        else:
            outcome = "correct_edits" if decision["predicted_through"] == wanted else "wrong_edits"
        counts[outcome] += 1
    return counts


@torch.inference_mode()
def sensitivity(bundles, rows):
    """Mask one modality at inference. This probes reliance without retraining."""
    x = torch.from_numpy(np.stack([a for a, _ in rows]))
    words, actions = q.base.language(q.TEST)
    truth_state = torch.tensor([q.j.STATES.index((r["channels"], r["through"])) for _, r in rows])
    truth_lobes = torch.tensor([r["lobes"] - 3 for _, r in rows])
    report = {}
    for mode in ("full", "no_wall_signature", "no_cameras", "no_text"):
        obs = x.clone()
        text = words.clone()
        if mode == "no_wall_signature":
            obs[:, 0, 8:] = 0
        elif mode == "no_cameras":
            # Remove all camera-derived tokens, including mouth summaries.
            obs[:, 1:] = 0
        elif mode == "no_text":
            text.zero_()
        scores = []
        for net, _, _ in bundles:
            expanded = obs.repeat_interleave(len(text), dim=0)
            labels = text.repeat(len(obs), 1)
            outputs = [net(a, b) for a, b in zip(expanded.split(64), labels.split(64), strict=True)]
            intent, state, lobes, _ = [
                torch.cat(parts).argmax(1) for parts in zip(*outputs, strict=True)
            ]
            scores.append(
                [
                    float((intent == actions.repeat(len(obs))).double().mean()),
                    float((state[:: len(text)] == truth_state).double().mean()),
                    float((lobes[:: len(text)] == truth_lobes).double().mean()),
                ]
            )
        report[mode] = dict(
            zip(("intent", "state", "lobes"), np.mean(scores, axis=0).tolist(), strict=True)
        )
    return report


def replay(root, prior, models, seeds):
    check(len(set(seeds)) == len(seeds) >= 2, "expected distinct seeds")
    splits = q.read(root)
    previous = []
    for i in range(4000000, 4000048):
        clean, _, r, _ = q.data.item(i)
        previous.append((clean, r))
    q.e.validate(dict(previous=previous, **{k: s["clean"] for k, s in splits.items()}))
    results = {}
    for version, loader, folder, name in (
        ("36", q.j.load, prior, "edit"),
        ("37", q.load, models, "joint"),
    ):
        paths = [folder / f"{name}-{seed}.pt" for seed in seeds]
        check(len(set(map(q.tools34.digest, paths))) == len(paths), "duplicate model")
        models_for_vote = [loader(p) for p in paths]
        results[version] = {}
        for key, rows in dict(previous=previous, **splits["test"]).items():
            results[version][key] = compare(
                models_for_vote,
                q.legacy(rows) if version == "36" else rows,
                q.e.CONFIRM if key == "previous" else q.TEST,
            )
        if version == "37":
            q.tools34.save(
                models / "sensitivity.json", sensitivity(models_for_vote, splits["test"]["clean"])
            )
    q.tools34.save(models / "agreement.json", results)
    return results


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "models"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2901, 2902])
    print(replay(**vars(parser.parse_args())))
