"""Shared release binding and inference for the upright cut classifiers.

Only callers score against targets or apply review policy. No training labels,
matching permutations or evaluation modules enter prediction.
"""

import re

from formacad.models import cut_recognition


def release_key(*digests):
    """Preserve the original, order-sensitive checkpoint format."""
    if len(digests) not in (1, 2) or any(
        not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in digests
    ):
        raise ValueError("expected one or two SHA-256 release digests")
    return ":".join(digests)


def checkpoint_path(weights, seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("expected a nonnegative integer seed")
    return weights / f"{seed}.pt"


def load(weights, seeds, *digests):
    """Restore distinct trusted local fits in caller order, retaining fit metadata."""
    release = release_key(*digests)
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct local fits")
    nets, metadata = [], []
    for seed in seeds:
        net, state = cut_recognition.restore(checkpoint_path(weights, seed), seed, release)
        nets.append(net)
        metadata.append(state)
    return nets, metadata


def infer(tokens, nets):
    """Return the depth rule, raw prediction and learned tie-break for each fit.

    A single detected region remains scoreable for historical comparisons.
    The review interface separately requires two or three regions.
    """
    if not nets or not 1 <= len(tokens) <= cut_recognition.LIMIT:
        raise ValueError("expected local fits and one to three detected regions")
    solver = cut_recognition.solve(tokens)
    rows = []
    for net in nets:
        raw = cut_recognition.predict(net, tokens)
        rows.append(
            dict(solver=solver, network=raw, network_solver=cut_recognition.solve(tokens, raw[0]))
        )
    return rows


def label(value):
    return dict(through=bool(value & 1), counterbore=bool(value & 2))


def inspect(obs, nets):
    if not nets:
        raise ValueError("expected at least one local fit")
    tokens, xy = cut_recognition.located_regions(obs)
    result = dict(
        approved=False,
        decision="ask",
        regions=[],
        registration_checked=False,
        scope="Upright two or three cut stock only. Verify camera alignment, locations, cut types and dimensions independently. Never use list position as an edit target.",
    )
    if len(tokens) not in (2, 3):
        result["reason"] = (
            "Unsupported detected region count. Inspect the source or supply a program."
        )
        return result
    rows = infer(tokens, nets)
    solver = rows[0]["solver"][0]
    predictions = [row["network"][0] for row in rows]
    for i, center in enumerate(xy):
        result["regions"].append(
            dict(
                observed_center_xy_mm=center.tolist(),
                depth_rule=label(solver[i]),
                raw_network=[label(row[i]) for row in predictions],
                disagreement=any(row[i] != solver[i] for row in predictions),
            )
        )
    return result
