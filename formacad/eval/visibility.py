"""Compare frozen and expanded cut recognition under paired missing image bands."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import compound_examples, visibility
from formacad.data.private_io import private_output, read_unique
from formacad.eval import cut_study, layout_transfer
from formacad.eval.baselines import RUNGS, risk_curve
from formacad.models import cut_recognition


def labels_at_regions(program, xy):
    """Training labels only. Invert the frozen scorer's truth-to-region permutation."""
    indices = tuple(range(len(xy)))
    match = layout_transfer.spatial(program, xy, [dict(index=(indices, 1.0))])[0]["index"]
    if match is None:
        return None
    truth = compound_examples.signature(program)
    return [truth[i] for i in np.argsort(match[0])]


def expanded(root, split, old):
    if split not in ("train", "validation"):
        raise ValueError("test excluded from fitting")
    features, labels = [], []
    retained = dict.fromkeys(visibility.ARMS, 0)
    for index in range(visibility.COUNTS[split]):
        program, arms = visibility.load(root, split, index)
        for arm, obs in arms.items():
            tokens, xy = cut_recognition.located_regions(obs)
            target = labels_at_regions(program, xy)
            if target is None:
                continue
            features.append(cut_recognition.padded(tokens))
            labels.append(target + [-100] * (cut_recognition.LIMIT - len(target)))
            retained[arm] += 1
    return (
        torch.cat((old[0], torch.stack(features))),
        torch.cat((old[1], torch.tensor(labels))),
    ), retained


def score(cases):
    # A prediction that misses its reference position is still an issued prediction.
    # Ground truth must never upgrade the simulated abstention policy.
    result = cut_study.evaluate([(truth, matched) for truth, _, matched in cases])
    for key, row in result["rungs"].items():
        scores, correct = [], []
        width = len(row["per_fit"])
        for truth, issued, matched in cases:
            for prediction, aligned in zip(issued[:width], matched[:width], strict=True):
                if prediction[key] is not None:
                    scores.append(prediction[key][1])
                    correct.append(aligned[key] is not None and aligned[key][0] == truth)
        row["unavailable_or_unmatched"] = row["missing"]
        row["missing"] = row["attempts"] - len(scores)
        row["curve"] = risk_curve(scores, correct, row["attempts"])
    return result


def paired(before, after):
    """Bootstrap the design, keeping both fits and observation conditions paired."""
    if not before or len(before) != len(after):
        raise ValueError("incomplete pairs")
    ids = np.random.default_rng(475).integers(len(before), size=(10000, len(before)))
    result = {}
    for key in RUNGS:
        differences = []
        for (truth, _, first), (target, _, second) in zip(before, after, strict=True):
            if truth != target:
                raise ValueError("misaligned targets")

            def fraction(rows):
                return np.mean([row[key] is not None and row[key][0] == truth for row in rows])

            differences.append(fraction(second) - fraction(first))
        low, high = np.percentile(np.asarray(differences)[ids].mean(axis=1), [2.5, 97.5])
        result[key] = dict(mean=float(np.mean(differences)), low=float(low), high=float(high))
    return result


def run(original, weights, root, output, verify=False):
    if not verify:
        private_output(output)
    torch.set_num_threads(1)
    prior = compound_examples.verify(original)
    combined = prior + ":" + visibility.verify(root)
    old = cut_study.supervised(original, "train")
    train, retained = expanded(root, "train", old)
    validation, selected = expanded(
        root, "validation", cut_study.supervised(original, "validation")
    )
    signatures = [
        compound_examples.signature(compound_examples.recipe("train", i))
        for i in range(compound_examples.COUNTS["train"])
    ]
    extra = [
        compound_examples.signature(visibility.recipe("train", i))
        for i in range(visibility.COUNTS["train"])
    ]
    controls = {
        "frozen": cut_study.Controls(old, signatures),
        "expanded": cut_study.Controls(train, signatures + extra),
    }
    nets = {key: [] for key in controls}
    fits = []
    for seed in cut_study.SEEDS:
        nets["frozen"].append(cut_recognition.restore(weights / f"{seed}.pt", seed, prior)[0])
        path = output / f"{seed}.pt"
        if not verify:
            torch.save(dict(cut_study.fit(train, validation, seed), release=combined), path)
        net, state = cut_recognition.restore(path, seed, combined)
        fits.append(state)
        nets["expanded"].append(net)
    cases = {key: {arm: [] for arm in visibility.ARMS} for key in controls}
    for index in range(visibility.COUNTS["test"]):
        program, arms = visibility.load(root, "test", index)
        for arm, obs in arms.items():
            tokens, xy = cut_recognition.located_regions(obs)
            for key, control in controls.items():
                issued = control.predict(tokens, nets[key])
                matched = layout_transfer.spatial(program, xy, issued)
                cases[key][arm].append((compound_examples.signature(program), issued, matched))
    summary = dict(
        counts=visibility.COUNTS,
        retained_train=retained,
        retained_validation=selected,
        total_supervised=[len(train[0]), len(validation[0])],
        fits=fits,
        scores={
            key: {arm: score(rows) for arm, rows in study.items()} for key, study in cases.items()
        },
        expanded_minus_frozen={
            arm: paired(cases["frozen"][arm], cases["expanded"][arm]) for arm in visibility.ARMS
        },
        partial_minus_paired={
            key: paired(study["paired"], study["partial"]) for key, study in cases.items()
        },
    )
    for name, obj in (("evidence", cases), ("summary", summary)):
        path = output / f"{name}.json"
        payload = json.dumps(obj, allow_nan=False)
        if verify:
            if read_unique(path) != json.loads(payload):
                raise ValueError("changed evidence or report")
        else:
            path.write_text(payload)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "weights", "root", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    os.umask(0o077)
    try:
        summary = run(**vars(parser.parse_args()))
    except Exception:
        raise SystemExit("Study failed. Check releases, checkpoints and destination.") from None
    for key, study in summary["scores"].items():
        for arm, scores in study.items():
            print(key, arm)
            print(cut_study.render(scores).replace("Correct genus", "Matched genus"))
            print(json.dumps(scores["paired_delta"]))
    print(json.dumps({key: value for key, value in summary.items() if key != "scores"}))
