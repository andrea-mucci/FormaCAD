"""Fresh paired test of learned initialization for the measured single-cut solver."""

import argparse
import json
import os
from pathlib import Path

import torch
from scipy.stats import binomtest

from formacad.data import axial_examples, camera, metrology_panel, private_io
from formacad.eval import axial_confirmation, metrology
from formacad.models import axial

COUNT = 256
MIN_GAIN = 0.02


def panel():
    prior = [
        axial_examples.recipe(split, i)
        for split, n in axial_examples.COUNTS.items()
        for i in range(n)
    ]
    prior.extend(axial_confirmation.registry())
    for cases in metrology_panel.frozen().values():
        prior.extend(program for _, program in cases)
    prior.extend(metrology_panel.recipe(4580000 + i) for i in range(64))
    seen = set(map(axial_examples.identity, prior))
    cases = []
    for seed in range(5311000, 5311000 + COUNT):
        program = metrology_panel.recipe(seed)
        key = axial_examples.identity(program)
        if key in seen:
            raise ValueError("overlapping geometry")
        seen.add(key)
        cases.append((seed + 100000, program))
    if axial_confirmation.digest(cases) != (
        "c9cc8e5127b68a33a62d543a11a6ae3db6a7abdcd281a0d1c54952d6310b1617"
    ):
        raise ValueError("changed single-cut confirmation panel")
    return cases


def contrast(pairs):
    """Simultaneous exact marginal bounds on paired discordances across both fits."""
    n = len(pairs)
    if not n:
        raise ValueError("empty panel")
    wins = sum(learned and not neutral for learned, neutral in pairs)
    losses = sum(neutral and not learned for learned, neutral in pairs)
    level = 1 - 0.05 / (2 * len(metrology.SEEDS))
    gain, harm = [
        binomtest(k, n).proportion_ci(confidence_level=level, method="exact")
        for k in (wins, losses)
    ]
    return dict(
        attempts=n,
        wins=wins,
        losses=losses,
        mean=(wins - losses) / n,
        low=gain.low - harm.high,
        high=gain.high - harm.low,
        learned=sum(a for a, _ in pairs),
        neutral=sum(b for _, b in pairs),
    )


def summarize(cases):
    if len(cases) != COUNT or len({case["capture"] for case in cases}) != COUNT:
        raise ValueError("missing or repeated observation")
    pairs = [case["scores"] for case in cases]
    rows = metrology.ladder(pairs)

    def passed(row, key):
        return bool(row[key] and row[key]["passed"])

    primary = {}
    raw = {}
    for i, seed in enumerate(metrology.SEEDS):
        primary[str(seed)] = contrast(
            [(passed(pair[i], "network_solver"), passed(pair[i], "solver")) for pair in pairs]
        )
        raw[str(seed)] = sum(passed(pair[i], "network") for pair in pairs)
    return dict(
        arms={"6": dict(rungs=rows)},
        raw_passes=raw,
        primary=primary,
        keep_learned_start=all(row["low"] > MIN_GAIN for row in primary.values()),
    )


def evaluate(controls, nets, seed, truth):
    _, obs = metrology.observe(seed, truth)
    capture = camera.camera_digest(obs)
    proposals = controls.predict(obs, nets)
    # Score once per identical proposal. A failed fit stays in the denominator.
    cache = {}
    scores = []
    for row in proposals:
        scored = {}
        for key, candidate in row.items():
            tag = json.dumps(candidate, sort_keys=True, allow_nan=False)
            if tag not in cache:
                cache[tag] = metrology.score(obs, candidate, truth)
            scored[key] = cache[tag]
        scores.append(scored)
    return dict(capture=capture, proposals=proposals, scores=scores)


def run(root, models, output, verify=False):
    designs = panel()
    paths, inputs = metrology.inputs(root, models, designs)
    if not verify:
        private_io.private_output(output)
    controls = metrology.Controls()
    nets = [axial.load(path) for path in paths]
    cases = [evaluate(controls, nets, seed, truth) for seed, truth in designs]
    summary = summarize(cases)
    private_io.study_results(output, dict(inputs=inputs, cases=cases), summary, verify=verify)
    print(metrology.render(summary))
    print(json.dumps({k: v for k, v in summary.items() if k != "arms"}, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "models", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
