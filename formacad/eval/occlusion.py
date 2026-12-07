"""Compare frozen request policies at equal cost under irregular outage and motion."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from formacad.data import occlusion, recapture
from formacad.data.axial_examples import digest
from formacad.data.private_io import private_output, study_results
from formacad.eval import cut_study, visibility
from formacad.eval import recapture as acquisition
from formacad.models import view_request


def patch_signal(obs):
    """Count dense missing patches supported by the opposite image in a 5×5 window."""
    front, rear = obs["mask"][2], obs["negative_mask"][2]
    scores = []
    for current, other in ((front, rear), (rear, front)):
        discrepancy = (other & ~current).astype(int)
        dense = ndimage.convolve(discrepancy, np.ones((5, 5), int), mode="constant") >= 13
        scores.append(int(dense.sum()))
    return 1 + int(scores[1] > scores[0]), max(scores)


def policies(initial, net, threshold):
    signals = [view_request.evidence(obs) for obs in initial]
    previous = acquisition.policies(signals, net, threshold)
    count = sum(bool(action) for action in previous["learned"])
    patches = [patch_signal(obs) for obs in initial]
    selected = set(sorted(range(len(initial)), key=lambda i: -patches[i][1])[:count])
    actions = dict(
        initial=previous["initial"],
        learned=previous["learned"],
        upper_first=previous["exploratory_priority"],
        patch=[choice if i in selected else 0 for i, (choice, _) in enumerate(patches)],
    )
    if any(sum(bool(a) for a in row) != count for key, row in actions.items() if key != "initial"):
        raise ValueError("unmatched request budgets")
    return actions


def summarize(rows, actions):
    return {
        name: dict(
            actions=[actions[name].count(i) for i in range(3)],
            score=visibility.score(cases),
            changes=acquisition.transitions(rows["initial"], cases),
            vs_initial=visibility.paired(rows["initial"], cases),
            vs_upper_first=visibility.paired(rows["upper_first"], cases),
            vs_learned=visibility.paired(rows["learned"], cases),
        )
        for name, cases in rows.items()
    }


def run(original, expanded, weights, training, request, root, output, verify=False):
    if not verify:
        private_output(output)
    torch.set_num_threads(1)
    panel = occlusion.verify(root)
    controls, nets = acquisition.frozen(original, expanded, weights)
    net, fit = view_request.restore(request, recapture.verify(training))
    records = [occlusion.load(root, i) for i in range(occlusion.COUNT)]
    actions = policies([arms["clear"][0] for _, arms in records], net, fit["threshold"])
    results = {}
    for arm in occlusion.CONDITIONS:
        cases = {name: [] for name in actions}
        for i, (target, views) in enumerate(records):
            scored = {
                action: acquisition.classify(target, views[arm][action], controls, nets)
                for action in {choices[i] for choices in actions.values()}
            }
            for name, choices in actions.items():
                cases[name].append(scored[choices[i]])
        results[arm] = cases
    proof = dict(
        panel=panel,
        request=digest(request),
        classifiers=[digest(weights / f"{seed}.pt") for seed in cut_study.SEEDS],
        actions=actions,
        results=results,
    )
    summary = {arm: summarize(rows, actions) for arm, rows in results.items()}
    study_results(output, proof, summary, verify=verify)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "expanded", "weights", "training", "request", "root", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    os.umask(0o077)
    try:
        result = run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit("Study failed. Check private releases, fits and destination.") from None
    for condition, rows in result.items():
        for name, row in rows.items():
            print(condition, name, row["actions"])
            print(cut_study.render(row["score"]).replace("Correct genus", "Matched genus"))
