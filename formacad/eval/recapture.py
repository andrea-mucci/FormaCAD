"""Compare initial, fixed-rule and learned acquisition using identical frozen predictors."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import compound_examples, recapture, visibility
from formacad.data.private_io import private_output, read_unique
from formacad.eval import cut_study, layout_transfer
from formacad.eval import visibility as study
from formacad.eval.baselines import RUNGS
from formacad.models import cut_recognition, view_request


def rule_correct(target, obs):
    tokens, xy = cut_recognition.located_regions(obs)
    labels = study.labels_at_regions(target, xy)
    return labels is not None and tuple(labels) == cut_recognition.solve(tokens)[0]


def supervise(root, split):
    if split not in ("train", "validation"):
        raise ValueError("test excluded from fitting")
    features, changes = [], []
    for index in range(recapture.COUNTS[split]):
        target, views = recapture.load(root, split, index)
        choice, _, signal = view_request.evidence(views[0])
        features.append(signal)
        changes.append(
            int(rule_correct(target, views[choice])) - int(rule_correct(target, views[0]))
        )
    return np.stack(features), np.array(changes)


def frozen(original, expanded, weights):
    release = compound_examples.verify(original) + ":" + visibility.verify(expanded)
    nets = [
        cut_recognition.restore(weights / f"{seed}.pt", seed, release)[0]
        for seed in cut_study.SEEDS
    ]
    train, _ = study.expanded(expanded, "train", cut_study.supervised(original, "train"))
    signatures = [
        compound_examples.signature(source.recipe("train", i))
        for source in (compound_examples, visibility)
        for i in range(source.COUNTS["train"])
    ]
    return cut_study.Controls(train, signatures), nets


def classify(target, obs, controls, nets):
    tokens, xy = cut_recognition.located_regions(obs)
    issued = controls.predict(tokens, nets)
    matched = layout_transfer.spatial(target, xy, issued)
    return compound_examples.signature(target), issued, matched


def policies(signals, net, threshold):
    """Choose before scoring. The offline severity comparator receives the same request count."""
    learned = [view_request.decide(signal, net, threshold) for signal in signals]
    ranked = sorted(range(len(signals)), key=lambda i: -signals[i][1])
    count = sum(bool(action) for action in learned)
    budget = set(ranked[:count])
    # Exploratory controls added after observing the directional request imbalance.
    front_first = set(
        sorted(ranked, key=lambda i: signals[i][0] != 1 or signals[i][1] <= 0)[:count]
    )
    return dict(
        initial=[0] * len(signals),
        severity=[signal[0] if i in budget else 0 for i, signal in enumerate(signals)],
        learned=learned,
        exploratory_front=[int(choice == 1 and severity > 0) for choice, severity, _ in signals],
        exploratory_priority=[
            signal[0] if i in front_first else 0 for i, signal in enumerate(signals)
        ],
        any_band=[choice if severity > 0 else 0 for choice, severity, _ in signals],
    )


def transitions(before, after):
    out = {}
    for key in RUNGS:
        width = 1 if key in RUNGS[:4] else len(cut_study.SEEDS)
        pairs = []
        for (truth, _, base), (target, _, final) in zip(before, after, strict=True):
            if truth != target:
                raise ValueError("unpaired targets")
            for a, b in zip(base[:width], final[:width], strict=True):
                pairs.append(tuple(row[key] is not None and row[key][0] == truth for row in (a, b)))
        out[key] = dict(recovered=pairs.count((False, True)), lost=pairs.count((True, False)))
    return out


def summarize(cases, actions):
    baseline = cases["initial"]
    return {
        arm: dict(
            actions=[actions[arm].count(i) for i in range(3)],
            # The depth rule emits exactly one label per detected region when count is supported.
            spatial_matches=sum(matched[0]["solver"] is not None for _, _, matched in rows),
            score=study.score(rows),
            changes=transitions(baseline, rows),
            vs_initial=study.paired(baseline, rows),
            vs_severity=study.paired(cases["severity"], rows),
        )
        for arm, rows in cases.items()
    }


def run(original, expanded, weights, root, output, verify=False):
    if not verify:
        private_output(output)
    torch.set_num_threads(1)
    release = recapture.verify(root)
    controls, nets = frozen(original, expanded, weights)
    path = output / "request.pt"
    if not verify:
        state = view_request.fit(supervise(root, "train"), supervise(root, "validation"))
        torch.save(dict(state, release=release), path)
    net, fit = view_request.restore(path, release)
    test = [recapture.load(root, "test", i) for i in range(recapture.COUNTS["test"])]
    actions = policies(
        [view_request.evidence(views[0]) for _, views in test], net, fit["threshold"]
    )
    cases = {name: [] for name in actions}
    for i, (target, views) in enumerate(test):
        scored = {
            action: classify(target, views[action], controls, nets)
            for action in {choices[i] for choices in actions.values()}
        }
        for name, choices in actions.items():
            cases[name].append(scored[choices[i]])
    summary = dict(counts=recapture.COUNTS, fit=fit, arms=summarize(cases, actions))
    for name, obj in (("evidence", dict(actions=actions, cases=cases)), ("summary", summary)):
        path = output / f"{name}.json"
        payload = json.dumps(obj, allow_nan=False)
        if verify:
            if read_unique(path) != json.loads(payload):
                raise ValueError("changed evidence or summary")
        else:
            path.write_text(payload)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "expanded", "weights", "root", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    os.umask(0o077)
    try:
        result = run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit("Study failed. Check private releases, fits and destination.") from None
    print(json.dumps(result["fit"]))
    for name, arm in result["arms"].items():
        print(name, arm["actions"], arm["spatial_matches"])
        print(cut_study.render(arm["score"]).replace("Correct genus", "Matched genus"))
