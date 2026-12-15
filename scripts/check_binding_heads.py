"""Offline diagnostic after the locked study. Print aggregates only, with no draft export."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from formacad.data import private_io
from formacad.eval import design_components
from formacad.inspect import design_consensus
from formacad.models import design_text
from scripts import check_readability, design_benchmark


def _reference(row):
    """Answer keys are used only for scoring, never as decoder inputs."""
    target = row["target"]
    if target is None:
        return {}
    labels = {"missing": None}
    if "twist" in target.values:
        labels["direction"] = "clockwise" if target.values["twist"] < 0 else "counterclockwise"
    if "clearance" in target.values:
        labels["basis"] = design_components._basis(row["family"], row["style"], row["pair"] % 8)
    return labels


def _variants(request, ops, roles, ask, missing, direction, basis):
    """Disable one readout at a time without retraining or changing encoder states."""
    complete = torch.zeros_like(missing)
    complete[0] = 1
    signed = torch.zeros_like(direction)
    signed[0] = 1
    # Without a clearance conversion, use the decoder's symmetric copy convention.
    for name, labels in (
        ("ordinary", (missing, direction, basis)),
        ("no_missing", (complete, direction, basis)),
        ("no_direction", (missing, signed, basis)),
    ):
        yield name, design_text.decode(request, ops, roles, ask, extended=True, binding=labels)
    # Choose the identity convention from the predicted program only.
    scores = dict(zip(design_text.ASSEMBLY_OPS, ops, strict=True))
    predicted = max(design_text.ASSEMBLY_PROGRAMS, key=lambda seq: sum(scores[o] for o in seq))
    gap = torch.zeros_like(basis)
    gap[design_text.BASES.index("radial" if "planter" in predicted else "diametral")] = 1
    yield (
        "no_basis",
        design_text.decode(
            request, ops, roles, ask, extended=True, binding=(missing, direction, gap)
        ),
    )


def replay_delta(actual, saved):
    """Compare every categorical output exactly, including each calibration cutoff.

    Small CPU float differences in confidence must never change which votes
    count. This check is for the offline diagnostic only. The original evidence
    and lock remain immutable, including their recorded confidence values.
    """
    left, right = actual.copy(), saved.copy()
    a, b = left.pop("confidence"), right.pop("confidence")
    if (
        left != right
        or not (0 <= a <= 1 and 0 <= b <= 1)
        or abs(a - b) > 1e-6
        or any((a >= cutoff) != (b >= cutoff) for cutoff in design_consensus.LEVELS)
    ):
        raise ValueError("raw replay mismatch")
    return abs(a - b)


@torch.inference_mode()
def measure(folder, study):
    read = private_io.read_unique
    models, vocab, policy = design_consensus.load(folder, bindings=True)
    if read(study / "review.json") != policy:
        raise ValueError("the operating point must match the completed study")
    rows = design_components.records()
    saved = [r for r in read(study / "evidence.json") if r["split"] == "fresh"]
    if len(saved) != len(rows):
        raise ValueError("incomplete evidence")
    omitted = design_components.omitted_fields()
    groups = defaultdict(Counter)
    deltas = []
    for start in range(0, len(rows), 48):
        batch = rows[start : start + 48]
        requests = [design_text.parse(r["text"], bindings=True, limit=192) for r in batch]
        words = design_text.encode(requests, vocab, max(len(r.tokens) for r in requests))
        for seed, model in enumerate(models):
            check_readability.cool()
            out = model(words)
            probabilities = out.roles.softmax(-1)
            asks = out.ask.sigmoid().tolist()
            auxiliary = [x.softmax(-1) for x in out[3:]]
            for i, (q, row) in enumerate(zip(requests, batch, strict=True)):
                target = row["target"]
                reference = _reference(row)
                if row["issue"] == "missing":
                    reference["missing"] = omitted[row["pair"]]
                heads = [x[i] for x in auxiliary]
                prediction = {
                    name: labels[int(scores.argmax())]
                    for name, labels, scores in zip(
                        ("missing", "direction", "basis"),
                        (design_text.MISSING, design_text.DIRECTIONS, design_text.BASES),
                        heads,
                        strict=True,
                    )
                }
                variants = dict(
                    _variants(
                        q,
                        out.operations[i].tolist(),
                        probabilities[i],
                        asks[i],
                        *heads,
                    )
                )
                ordinary = variants["ordinary"]
                stored = saved[start + i]["network"][seed]
                deltas.append(replay_delta(design_benchmark.grade(ordinary, target), stored))
                subsets = ["complete" if target else "negative"]
                if "basis" in reference:
                    radial = reference["basis"] == "radial"
                    subsets.append("converted" if radial != ("planter" in target.ops) else "native")
                if "direction" in reference:
                    subsets.append(reference["direction"])
                if row["issue"] == "missing":
                    subsets.append("omissions")
                for key in subsets:
                    counts = groups[key]
                    if seed == 0:
                        counts["tokens"] += len(q.tokens)
                        counts["unknown"] += sum(t not in vocab for t in q.tokens)
                    counts["attempts"] += 1
                    for name, expected in reference.items():
                        counts[name + "_n"] += 1
                        counts[name + "_correct"] += prediction[name] == expected
                    for name, draft in variants.items():
                        counts[name + "_exact"] += draft.program == target
                        counts[name + "_wrong"] += (
                            draft.program is not None and draft.program != target
                        )
                        if key == "omissions":
                            counts[name + "_specific"] += (
                                draft.reason == "missing-" + reference["missing"]
                            )
    return dict(
        vocabulary=len(vocab),
        groups=groups,
        replay=dict(
            attempts=len(deltas),
            confidence_changes=sum(x > 0 for x in deltas),
            max_delta=max(deltas),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    torch.set_num_threads(1)
    print(json.dumps(measure(args.models, args.study), sort_keys=True))
