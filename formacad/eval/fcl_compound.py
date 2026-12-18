"""Reproducible, structured two-stage diagnostics. No text or model calls.

Exercise every shaft assignment and perturb one shared length at a time.
With --cad, additionally check four fully specified static configurations.
"""

import argparse
import json
from collections import Counter
from fractions import Fraction
from itertools import product

from formacad.fcl import compound
from formacad.fcl.evidence_check import decimal
from formacad.fcl.spec import require

from .fcl_conversation import _answer


def _layout(i):
    shaft = 13 + i % 4
    key = ("3.5", "3.75", "4", "4.25")[i % 4]
    return [
        dict(
            gears=dict(Amber=18 + i % 11, Cobalt=36 - i % 7),
            intermediate=None,
            dimensions=dict(
                module=("1.75", "2", "2.25")[i % 3],
                shaft=str(shaft),
                face="shaft-1",
                key=key,
                gap="0.08",
                backlash="gap+0.14",
            ),
        ),
        dict(
            gears=dict(Jade=19 + i % 9, Umber=35 - i % 8),
            intermediate=None,
            dimensions=dict(
                module=("2.5", "2", "1.875")[i % 3],
                shaft="face-1",
                face=str(shaft + 1),
                key=key,
                gap="0.125",
                backlash="gap*2",
            ),
        ),
    ]


def _reference(stages, choices):
    ratios = []
    centres = []
    for i, (stage, name) in enumerate(zip(stages, choices, strict=True)):
        gear = stage["gears"]
        common = gear[name]
        (free,) = [n for k, n in gear.items() if k != name]
        ratios.append(-Fraction(common, free) if i else -Fraction(free, common))
        centres.append(Fraction(stage["dimensions"]["module"]) * (common + free) / 2)
    return ratios, centres


def _path(stages, choices):
    ratios, centres = _reference(stages, choices)
    session = compound.Session()
    v = session.start(stages, closed=True)
    for i, name in enumerate(choices):
        q = v["question"]
        require(
            q["field"] == f"stage{i + 1}.intermediate"
            and set(q["options"]) == set(stages[i]["gears"])
        )
        require(v["output_per_input_turn"] is None and not v["approved"])
        before = v
        v = session.reply(_answer(v, q["field"], name))
        require(before["revision"] != v["revision"] and not v["approved"])
        require(before["stages"][:i] == v["stages"][:i])
        for j, stage in enumerate(v["stages"]):
            require(stage["dimensions"] == stages[j]["dimensions"])
            require(stage["resolved_mm"] == before["stages"][j]["resolved_mm"])
            require(Fraction(stage["centre_distance_mm"]) == centres[j])
        require(Fraction(v["stages"][i]["output_per_input_turn"]) == ratios[i])
    require(v["question"] is None and v["common_shaft"]["gears"] == list(choices))
    require(Fraction(v["output_per_input_turn"]) == ratios[0] * ratios[1])
    return v


def _static(i, choices, v):
    from formacad.fcl.kernel import compound as kernel

    stages = _layout(i)
    for stage, name in zip(stages, choices, strict=True):
        stage["intermediate"] = name
    distance = ("1", "2.5", "8", "20")[i]
    receipt = kernel.check(stages, closed=True, separation_mm=distance)
    require(not receipt["approved"] and receipt["revision"] == v["revision"])
    nominal = _reference(stages, choices)[1]
    require(Fraction(receipt["output_per_input_turn"]) == Fraction(v["output_per_input_turn"]))
    for key in ("direct", "step"):
        row = receipt[key]
        require(row["solids"] == 11 and row["pairs"] == 55)
        require(abs(row["face_separation_mm"] - float(distance)) < 1e-6)
        require(row["max_overlap_mm3"] < 1e-7 and abs(row["min_radial_mm"] - 0.04) < 1e-6)
        for actual, expected in zip(row["centre_distances_mm"], nominal, strict=True):
            require(abs(actual - float(expected)) < 1e-6)
        shaft = 13 + i % 4
        spans = [shaft + 5, 2 * shaft + float(distance) + 6, shaft + 7]
        for actual, expected in zip(row["shaft_lengths_mm"], spans, strict=True):
            require(abs(actual - expected) < 1e-6)


def score(*, cad=False):
    totals = Counter(layouts=24)
    for i in range(24):
        stages = _layout(i)
        for branch, choices in enumerate(product(*(s["gears"] for s in stages))):
            totals["paths"] += 1
            check = cad and i == branch
            totals["static_attempts"] += int(check)
            try:
                view = _path(stages, choices)
                totals["exact"] += 1
                if check:
                    _static(i, choices, view)
                    totals["static_passed"] += 1
            except (TypeError, KeyError, ValueError, RuntimeError, IndexError):
                totals["failed"] += 1
        for field in ("key", "shaft"):
            changed = _layout(i)
            dims = changed[1]["dimensions"]
            dims[field] = (
                "face-1.000001"
                if field == "shaft"
                else decimal(Fraction(dims["key"]) + Fraction(1, 1000000))
            )
            totals["conflicts"] += 1
            try:
                compound.review(changed, closed=True)
            except ValueError as exc:
                totals["rejected"] += int(
                    str(exc) == f"Intermediate shaft requires matching {field} dimensions"
                )
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cad", action="store_true")
    print(json.dumps(score(cad=parser.parse_args().cad), sort_keys=True))
