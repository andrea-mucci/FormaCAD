"""Find the nearest verified alternatives to a refused numeric conversation edit."""

from copy import deepcopy
from decimal import Decimal, InvalidOperation
from math import isfinite

from . import affine, dialog10, repair7
from .hybrid_native import graph_digest, require


def distance(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Use a positive distance in mm.") from exc
    require(
        number.is_finite() and Decimal("0.000001") <= number <= 10000,
        "Distances must be between 0.000001 and 10000 mm.",
    )
    require(Decimal(str(float(number))) == number, "Use a representable grid distance.")
    return number


def rejected_target(state):
    require(
        state["status"] == "refused" and not state["pending"] and state["history"],
        "Use /fit after a rejected numeric edit with an unambiguous target.",
    )
    row = state["history"][-1]
    command = row.get("command") or row["text"]
    require(len(command) <= 512, "Use a shorter edit instruction.")
    current = state["request"]

    def resolve(phrase):
        keys = dialog10.options(current, phrase, state["focus"])
        require(len(keys) == 1, "Name one independent dimension before asking for alternatives.")
        return keys[0]

    trial, key = dialog10.draft(current, dialog10.clean11(command), resolve)
    require(
        key in trial["parameters"]
        and key in current["parameters"]
        and trial.get("relations", {}) == current.get("relations", {}),
        "Only independent numeric edits can be adjusted.",
    )
    value = trial["parameters"][key]
    require(isfinite(value) and abs(value) <= 100000, "Requested value is out of range.")
    return key, trial


def suggest(state, tolerance, step):
    """Scan both directions equally. Return all ties at the first feasible grid distance."""
    limit, spacing = distance(tolerance), distance(step)
    require(
        1 <= limit // spacing <= 100,
        "Choose a step giving 1 to 100 increments within the tolerance.",
    )
    key, trial = rejected_target(state)
    requested = trial["parameters"][key]
    original = state["request"]
    failure = repair7.verify(trial)
    require(
        not failure["ok"],
        "The proposed solid is valid. Resolve the wording or review decision first.",
    )
    report = dict(
        state_sha256=graph_digest(state),
        field=key,
        requested_mm=requested,
        tolerance_mm=float(limit),
        step_mm=float(spacing),
        failure=failure,
        attempts=[],
        choices=[],
    )
    before = affine.expand_parameters(original)
    for i in range(1, int(limit // spacing) + 1):
        for sign in (-1, 1):
            target = Decimal(str(requested)) + sign * i * spacing
            value = float(target)
            if value == original["parameters"][key]:
                continue
            candidate = deepcopy(original)
            candidate["parameters"][key] = value
            checked = repair7.verify(candidate)
            report["attempts"].append(dict(value_mm=value, **checked))
            if checked["ok"]:
                after = affine.expand_parameters(candidate)
                changes = {k: [before[k], v] for k, v in after.items() if v != before[k]}
                report["choices"].append(
                    dict(
                        value_mm=value,
                        delta_mm=float(sign * i * spacing),
                        changed_mm=changes,
                        command=f"set parameter {key} to {target:f} mm",
                    )
                )
        if report["choices"]:
            break
    return report


def apply(state, report, index):
    """Accept only an explicitly selected, reproducible alternative and revalidate it."""
    from . import dialog11

    require(
        type(index) is int and 1 <= index <= len(report["choices"]), "Choose a listed alternative."
    )
    require(
        report.get("state_sha256") == graph_digest(state),
        "The conversation changed. Run /fit again.",
    )
    fresh = suggest(state, report["tolerance_mm"], report["step_mm"])
    require(fresh["choices"] == report["choices"], "Alternatives changed. Run /fit again.")
    choice = fresh["choices"][index - 1]
    result = dialog11.turn(state, choice["command"])
    expected = deepcopy(state["request"])
    expected["parameters"][fresh["field"]] = choice["value_mm"]
    require(
        result["status"] == "applied" and result["request"] == expected,
        "Correction could not be reproduced. No change applied.",
    )
    return result
