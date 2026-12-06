"""Joint dimensional uncertainty for one upright stock with one centered bore."""

import math
from statistics import mean

from formacad.kernel import axial_program

CENTER = ("center_x", "center_y", "center_z")
FIELDS = (*axial_program.DIMENSIONS, *CENTER)
VERSION = "axial-joint-v1"
GROUPS = ("box-blind", "box-through", "cylinder-blind", "cylinder-through")
LABELS = dict(
    width="outer X span",
    length="outer Y span",
    height="outer Z span",
    diameter="bore diameter",
    depth="cut depth from the top",
    **{key: f"stock midpoint {key[-1].upper()} coordinate in the capture frame" for key in CENTER},
)


def values(program):
    axial_program.validate(program)
    return {
        **{k: program[k] for k in axial_program.DIMENSIONS},
        **dict(zip(CENTER, program["center"], strict=True)),
    }


def _group(prediction):
    return prediction["solid"] + ("-through" if prediction["through"] else "-blind")


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _errors(pair):
    truth, prediction = pair
    target = values(truth)
    if prediction is None:
        return None, None
    estimate = values(prediction)
    return _group(prediction), {k: abs(target[k] - estimate[k]) for k in FIELDS}


def calibrate(pairs, coverage=0.9):
    """One independent design per pair in a fixed order, disjoint from model selection."""
    rows = list(map(_errors, pairs))
    if not rows or not _number(coverage) or not 0 < coverage < 1:
        raise ValueError("need calibration observations and a probability")
    split = len(rows) // 3
    # Freeze scale estimates before looking at conformal scores.
    pooled = [errors for _, errors in rows[:split] if errors is not None]
    scales = {}
    for name in GROUPS:
        local = [errors for group, errors in rows[:split] if group == name]
        sample = local if len(local) >= 4 else pooled
        scales[name] = {
            k: max(0.01, math.sqrt(mean(e[k] ** 2 for e in sample))) if sample else 1.0
            for k in FIELDS
        }
    scores = sorted(
        math.inf if errors is None else max(errors[k] / scales[group][k] for k in FIELDS)
        for group, errors in rows[split:]
    )
    rank = math.ceil((len(scores) + 1) * coverage)
    quantile = (scores + [math.inf])[rank - 1]
    return dict(
        version=VERSION,
        coverage=coverage,
        scale_count=split,
        score_count=len(scores),
        rank=rank,
        failed=sum(e is None for _, e in rows),
        scales=scales,
        quantile=quantile if math.isfinite(quantile) else None,
    )


def _validate(calibration):
    if calibration["version"] != VERSION or set(calibration["scales"]) != set(GROUPS):
        raise ValueError("unknown calibration format")
    for scale in calibration["scales"].values():
        if set(scale) != set(FIELDS) or any(not _number(v) or v <= 0 for v in scale.values()):
            raise ValueError("invalid calibration scales")
    q = calibration["quantile"]
    n, level = calibration["score_count"], calibration["coverage"]
    if (
        type(n) is not int
        or n <= 0
        or not _number(level)
        or not 0 < level < 1
        or calibration["rank"] != math.ceil((n + 1) * level)
        or (q is not None and (not _number(q) or q < 0 or calibration["rank"] > n))
    ):
        raise ValueError("invalid calibration rank")


def _links(program):
    links = {}
    if program["solid"] == "cylinder":
        links["length"] = "width"
    if program["through"]:
        links["depth"] = "height"
    return links


def _supply(program, supplied):
    """Explicit replies in mm. Reject contradictory dimensions or impossible geometry."""
    if not isinstance(supplied, dict) or set(supplied) - set(FIELDS):
        raise ValueError("supply named scalar dimensions only")
    links = _links(program)
    updates = {}
    for k, v in supplied.items():
        key = links.get(k, k)
        if not _number(v) or (key in updates and updates[key] != v):
            raise ValueError("invalid or contradictory measurement")
        updates[key] = v
    for linked, key in links.items():
        if key in updates:
            updates[linked] = updates[key]
    center = [updates.get(k, v) for k, v in zip(CENTER, program["center"], strict=True)]
    changes = {k: v for k, v in updates.items() if k not in CENTER}
    return axial_program.edit(program, center=center, **changes), set(updates)


def assess(calibration, prediction, supplied=None, tolerance=0.5):
    """Ask when any independent dimension or its dependent exceeds the tolerance."""
    _validate(calibration)
    if not _number(tolerance) or tolerance <= 0:
        raise ValueError("expected positive tolerance in mm")
    if supplied is None:
        supplied = {}
    result = dict(
        decision="ask",
        review_required=True,
        approved=False,
        tolerance_mm=tolerance,
        topology_calibrated=False,
        supplied_mm=supplied,
        intervals_mm=dict.fromkeys(FIELDS),
        ask_fields=[],
        program=None,
        questions=["Can you confirm the stock, centered bore and through or blind state?"],
    )
    if prediction is None:
        if supplied:
            raise ValueError("cannot apply dimensions without a draft")
        result["questions"].append("Can you provide another capture or a dimensioned drawing?")
        return result
    estimate = values(prediction)
    corrected, affected = _supply(prediction, supplied)
    corrected_values = values(corrected)
    links = _links(prediction)
    q = calibration["quantile"]
    scales = calibration["scales"][_group(prediction)]
    priority = {}
    for k, v in estimate.items():
        if k in affected:
            result["intervals_mm"][k] = [corrected_values[k]] * 2
            continue
        radius = math.inf if q is None else q * scales[k]
        if math.isfinite(radius):
            result["intervals_mm"][k] = [v - radius, v + radius]
        if radius > tolerance:
            key = links.get(k, k)
            priority[key] = max(priority.get(key, 0), radius)
    fields = sorted(priority, key=priority.get, reverse=True)
    result.update(
        program=corrected,
        ask_fields=fields,
        decision="ask" if fields else "review",
        linked_from_supply=sorted(affected - set(supplied)),
    )
    result["questions"].extend(f"What is the {LABELS[k]} in mm? ({k})" for k in fields)
    return result


def covers(result, truth):
    target = values(truth)
    return all(
        bounds is not None and bounds[0] <= target[k] <= bounds[1]
        for k, bounds in result["intervals_mm"].items()
    ) and set(result["intervals_mm"]) == set(FIELDS)


def local_frame(result):
    """Explicitly discard world placement for standalone stock. Never infer a datum."""
    if set(result["supplied_mm"]).intersection(CENTER):
        raise ValueError("world coordinates conflict with local placement")
    if result["program"] is None:
        return dict(result, frame="local")
    fields = [k for k in result["ask_fields"] if k not in CENTER]
    return dict(
        result,
        frame="local",
        world_estimate=result,
        program=axial_program.edit(result["program"], center=[0.0, 0.0, 0.0]),
        intervals_mm={k: None if k in CENTER else v for k, v in result["intervals_mm"].items()},
        ask_fields=fields,
        decision="ask" if fields else "review",
        questions=[
            result["questions"][0],
            *[f"What is the {LABELS[k]} in mm? ({k})" for k in fields],
        ],
    )
