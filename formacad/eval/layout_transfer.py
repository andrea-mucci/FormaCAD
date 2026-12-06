"""Paired layout stress for ordered feature labels on unseen compound stock."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from formacad.data import compound_examples, opposing
from formacad.eval import cut_study
from formacad.kernel import compound_stock
from formacad.kernel.section_loft import tessellate
from formacad.models import cut_recognition
from formacad.data.private_io import private_output

COUNT = 96


def pair(index):
    # Independent draws outside the release. The paired layouts share nominal cuts.
    base = compound_examples.draw(4660000 + index, index)
    rng = np.random.default_rng(4680000 + index)
    base["length"] = base["width"]
    positions = np.linspace(-24, 24, len(base["groups"]))
    for x, group in zip(positions, base["groups"].values(), strict=True):
        group["offsets"] = [[float(x), float(rng.uniform(-0.25, 0.25))]]
    rotated = copy.deepcopy(base)
    for group in rotated["groups"].values():
        x, y = group["offsets"][0]
        group["offsets"] = [[-y, x]]
    return compound_stock.validate(base), compound_stock.validate(rotated)


def panel():
    seen = {
        compound_examples.identity(compound_examples.recipe(split, i))
        for split, n in compound_examples.COUNTS.items()
        for i in range(n)
    }
    pairs = []
    for index in range(COUNT):
        cases = pair(index)
        key = compound_examples.identity(cases[0])
        if key in seen:
            raise ValueError("overlapping geometry")
        seen.add(key)
        pairs.append(cases)
    digest = hashlib.sha256(json.dumps(pairs, sort_keys=True).encode()).hexdigest()
    if digest != "caad6801d8e89750b7b17b2cb224440efdf397e8c2277e8e6ed4abc4365f40dd":
        raise ValueError("changed layout panel")
    return pairs


def unordered(cases):
    return [
        (
            tuple(sorted(truth)),
            [
                {
                    key: None if outcome is None else (tuple(sorted(outcome[0])), outcome[1])
                    for key, outcome in row.items()
                }
                for row in predictions
            ],
        )
        for truth, predictions in cases
    ]


def spatial(program, xy, predictions):
    """Score only. Match by location before checking labels, with a fixed 2 mm radius."""
    target = np.array([cut[:2] for cut in sorted(compound_stock.cuts(program), key=lambda c: c[0])])
    order = None
    if len(target) == len(xy):
        distances = np.linalg.norm(target[:, None, :] - xy[None, :, :], axis=2)
        rows, cols = linear_sum_assignment(np.where(distances <= 2, distances, 1e6))
        if np.all(distances[rows, cols] <= 2):
            order = cols

    def associate(outcome):
        if order is None or outcome is None or len(outcome[0]) != len(order):
            return None
        labels, confidence = outcome
        return tuple(labels[i] for i in order), confidence

    return [{key: associate(value) for key, value in row.items()} for row in predictions]


def run(root, weights, output, verify=False):
    if not verify:
        private_output(output)
    torch.set_num_threads(1)
    release = compound_examples.verify(root)
    nets = []
    for seed in cut_study.SEEDS:
        net, _ = cut_recognition.restore(weights / f"{seed}.pt", seed, release)
        nets.append(net)
    controls = cut_study.Controls(
        cut_study.supervised(root, "train"),
        [
            compound_examples.signature(compound_examples.recipe("train", i))
            for i in range(compound_examples.COUNTS["train"])
        ],
    )
    evidence = {"horizontal": [], "vertical": []}
    matched = {arm: [] for arm in evidence}
    for i, programs in enumerate(panel()):
        for arm, program in zip(evidence, programs, strict=True):
            triangles = tessellate(compound_stock.build(program))
            obs = opposing.capture_triangles(triangles, 4690000 + i)[1]
            tokens, xy = cut_recognition.located_regions(obs)
            predictions = controls.predict(tokens, nets)
            truth = compound_examples.signature(program)
            evidence[arm].append((truth, predictions))
            matched[arm].append((truth, spatial(program, xy, predictions)))
    summary = {
        arm: dict(
            spatial=cut_study.evaluate(matched[arm]),
            ordered=cut_study.evaluate(cases),
            unordered=cut_study.evaluate(unordered(cases)),
        )
        for arm, cases in evidence.items()
    }
    for name, obj in (("evidence", evidence), ("matched", matched), ("summary", summary)):
        path = output / f"{name}.json"
        payload = json.dumps(obj, allow_nan=False)
        if verify:
            if json.loads(path.read_text()) != json.loads(payload):
                raise ValueError("changed layout evidence")
        else:
            path.write_text(payload)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    os.umask(0o077)
    try:
        result = run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit(
            "Layout replay failed. Check release, checkpoints and fresh private output."
        ) from None
    for arm, scores in result.items():
        for metric, summary in scores.items():
            print(arm, metric)
            print(cut_study.render(summary))
