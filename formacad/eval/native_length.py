"""Fit and replay nominal pad length recovery. All outputs stay local."""

from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
import torch

from formacad.data.private_io import private_output, read_unique, study_results
from formacad.eval import real
from formacad.eval.baselines import RUNGS
from formacad.eval.native_release import require
from formacad.kernel import native_pad
from formacad.models import pad_length

SEEDS = (5101, 5102)
ARMS = (*RUNGS, "equal")


def load(root, digest):
    path = root / "release.json"
    require(real.file_hash(path) == digest)
    release = read_unique(path)
    require(release["schema"] == "nominal-pad-v1" and release["physical"] is False)
    train, test = [], []
    groups, seen = {}, set()
    for case in release["cases"]:
        split, group, key = (case[k] for k in ("split", "group", "profile"))
        require(split in ("train", "test") and group and groups.setdefault(group, split) == split)
        require(re.fullmatch("[a-f0-9]{64}", key) and key not in seen)
        seen.add(key)
        obs = None
        if case["capture"] is not None:
            path = root / (key + ".npz")
            require(real.file_hash(path) == case["capture"])
            with np.load(path, allow_pickle=False) as archive:
                obs = dict(archive)
        (train if split == "train" else test).append((case, obs))
    require(train and test)
    return train, test


def predictions(obs, features, targets, model):
    values, box = pad_length.readings(obs)
    x = pad_length.descriptor(values)
    nearest = np.argmin(np.linalg.norm(features - x, axis=1))
    with torch.no_grad():
        learned = float(model(torch.from_numpy(x)))
    return dict(
        median=float(np.median(targets)),
        box=box,
        nearest=float(targets[nearest]),
        solver=pad_length.refine(values, box),
        network=learned,
        network_solver=pad_length.refine(values, learned),
        equal=float(x.mean()),
    )


def score(recipe, estimate):
    error = abs(estimate - recipe["length_mm"])
    proposal = dict(recipe, length_mm=estimate)
    try:
        require(np.isfinite(estimate) and estimate > 0)
        native_pad.verify_edit(proposal)
        reopened = True
    except Exception:
        reopened = False
    return dict(
        length_mm=estimate,
        error_mm=error,
        reopened=reopened,
        success=reopened and error <= 0.5 and 1.1 * error <= 0.5,
    )


def persist(folder, recipe, estimate, verify):
    """Bind retained editable predictions and both STEP exports to the replay."""
    proposal = dict(recipe, length_mm=estimate)
    if not verify:
        folder.parent.mkdir(parents=True, exist_ok=True)
        native_pad.verify_edit(proposal, output=folder)
    require(read_unique(folder / "recipe.json") == proposal)
    return {
        name: real.file_hash(folder / name)
        for name in ("recipe.json", "edited.json", "original.step", "edited.step")
    }


def aggregate(rows):
    summary = {}
    for arm in ARMS:
        returned = [r["scores"][arm] for r in rows if r["scores"]]
        summary[arm] = dict(
            attempts=len(rows),
            returned=len(returned),
            reopened=sum(x["reopened"] for x in returned),
            success=sum(x["success"] for x in returned),
            mae_mm=float(np.mean([x["error_mm"] for x in returned])) if returned else None,
        )
    grouped = defaultdict(list)
    for row in rows:
        scores = row["scores"]
        grouped[row["group"]].append(
            [
                int(scores["network"]["success"]) - int(scores[k]["success"]) if scores else 0
                for k in ("box", "nearest", "solver")
            ]
        )
    delta = np.array([np.mean(x, axis=0) for x in grouped.values()])
    interval = None
    if len(delta) > 1:
        rng = np.random.default_rng(5103)
        draws = delta[rng.integers(len(delta), size=(5000, len(delta)))].mean(axis=1)
        interval = np.percentile(draws, [2.5, 97.5], axis=0).tolist()
    return dict(
        arms=summary,
        groups=len(delta),
        paired_success_vs_box_nearest_solver=delta.mean(axis=0).tolist(),
        group_interval_95=interval,
        missing_rear_refused=sum(r["missing_refused"] for r in rows),
        missing_rear_attempts=sum(bool(r["scores"]) for r in rows),
    )


def run(root, digest, output, verify=False):
    torch.set_num_threads(1)
    train, test = load(root, digest)
    usable = [(r, obs) for r, obs in train if obs is not None]
    require(usable)
    features = np.stack([pad_length.descriptor(pad_length.readings(obs)[0]) for _, obs in usable])
    targets = np.array([r["recipe"]["length_mm"] for r, _ in usable])
    groups = [r["group"] for r, _ in usable]
    if not verify:
        private_output(output)
    evidence = {}
    results = {}
    for seed in SEEDS:
        model = pad_length.fit(features, targets, groups, seed)
        path = output / f"{seed}.pt"
        if verify:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            require(saved["release"] == digest and saved["seed"] == seed)
            state = model.state_dict()
            require(state.keys() == saved["state"].keys())
            for key, tensor in state.items():
                other = saved["state"][key]
                require(other.dtype == tensor.dtype and torch.equal(tensor, other))
        else:
            torch.save(dict(release=digest, seed=seed, state=model.state_dict()), path)
        rows = []
        for case, obs in test:
            scores = {}
            refused = False
            if obs is not None:
                estimates = predictions(obs, features, targets, model)
                scores = {k: score(case["recipe"], v) for k, v in estimates.items()}
                for arm, result in scores.items():
                    if result["reopened"]:
                        folder = output / "proposals" / str(seed) / case["profile"] / arm
                        result["files"] = persist(
                            folder, case["recipe"], result["length_mm"], verify
                        )
                try:
                    predictions(
                        dict(obs, negative_mask=np.zeros_like(obs["negative_mask"])),
                        features,
                        targets,
                        model,
                    )
                except ValueError:
                    refused = True
            rows.append(
                dict(
                    group=case["group"],
                    profile=case["profile"],
                    scores=scores,
                    missing_refused=refused,
                )
            )
        evidence[str(seed)] = rows
        results[str(seed)] = aggregate(rows)
    summary = dict(
        train_attempts=len(train),
        trained=len(usable),
        train_groups=len(set(groups)),
        physical=False,
        manual_review=True,
        results=results,
    )
    study_results(output, dict(release=digest, results=evidence), summary, verify=verify)
    return summary


def main():
    parser = real.Parser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("digest")
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    try:
        args = parser.parse_args()
        with real.quiet():
            result = run(**vars(args))
        print(json.dumps(result, sort_keys=True))
    except Exception:
        raise SystemExit(
            "Nominal length study refused. Check the private release and replay inputs."
        ) from None


if __name__ == "__main__":
    main()
