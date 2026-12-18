"""Aggregate local CAD checks for the four public compound fixtures.

For each direct and reopened geometry, perturb the output speed, one
intermediate key and the initial tooth phase of each pair independently.
"""

import json
from collections import Counter
from fractions import Fraction
from itertools import product

from formacad.fcl.kernel import compound_motion as motion
from formacad.fcl.spec import require

from .fcl_compound import _layout, _reference


def _faults(train):
    index = motion.WITNESS
    source, centre, output = motion._turns(train.sizes, index)
    yield (
        "ratio",
        "external mesh ratio",
        lambda: motion._balance(train.sizes, (source, centre, -output), index),
    )
    _, seat, key = max((row for row in train.keys if row[0] == 1), key=lambda row: row[1].z)
    slipped = motion._rotate(key, seat.x, centre + Fraction(1, 360))
    yield "key", "key tracking", lambda: train._key(seat, slipped, centre)
    for k, size in enumerate(train.sizes):
        turns = (0, Fraction(1, 2 * size.driven))
        yield (
            "phase",
            "insufficient sampled clearance",
            lambda k=k, turns=turns: motion._spacing(
                train.centres[k : k + 2], train.rims[k], turns
            ),
        )


def _fixture(i, totals):
    stages = _layout(i)
    choices = list(product(*(row["gears"] for row in stages)))[i]
    for stage, name in zip(stages, choices, strict=True):
        stage["intermediate"] = name
    ratios, _ = _reference(stages, choices)

    def verify(axes, bodies):
        train = motion._Motion(axes, bodies[::-1])
        result = train.inspect()
        for kind, reason, probe in _faults(train):
            totals[kind + "_attempted"] += 1
            try:
                probe()
            except ValueError as exc:
                totals[kind + "_rejected"] += int(str(exc) == reason)
        return result

    receipt = motion._run(stages, ("1", "2.5", "8", "20")[i], True, verify)
    require(not receipt["approved"])
    require(Fraction(receipt["output_per_input_turn"]) == ratios[0] * ratios[1])
    for key in ("direct", "step"):
        result = receipt[key]
        first, middle, last = map(Fraction, result["witness_turns"])
        require(first > 0 and middle / first == ratios[0] and last / middle == ratios[1])
        require(result["witness_keys"] == 4 and result["witness"]["pairs"] == 55)
        require(result["witness"]["max_overlap_mm3"] < 1e-7)
        require(result["mesh_tests"] == 2 * result["poses"] == 2 * motion.SAMPLES)
        require(min(result["min_sampled_tooth_gaps_mm"]) > motion.ALLOCATION)
    return receipt


def score():
    totals = Counter(fixtures=4, planned_controls=32, passed=0)
    gaps = []
    for i in range(totals["fixtures"]):
        try:
            receipt = _fixture(i, totals)
            totals["passed"] += 1
            for key in ("direct", "step"):
                row = receipt[key]
                totals[key + "_poses"] += row["poses"]
                totals["mesh_tests"] += row["mesh_tests"]
                totals["moved_checks"] += 1
                totals["moved_booleans"] += row["witness"]["boolean_pairs"]
                gaps.extend(row["min_sampled_tooth_gaps_mm"])
        except (ValueError, KeyError, TypeError, IndexError, RuntimeError):
            totals["failed"] += 1
    rejected = sum(totals[key + "_rejected"] for key in ("ratio", "key", "phase"))
    return dict(totals, rejected=rejected, minimum_sample_mm=min(gaps, default=None))


if __name__ == "__main__":
    print(json.dumps(score(), sort_keys=True))
