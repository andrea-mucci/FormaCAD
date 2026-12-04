"""Nearest verified corrections on two explicitly bounded millimetre axes."""

from collections import Counter
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import sqrt

from . import affine, design, dialog10, repair7, repair11, unified_geometry
from .hybrid_native import graph_digest, require

LIMIT = 4096


def changed(request, values):
    return request | dict(parameters=request["parameters"] | values)


def differences(before, after):
    return {k: [before[k], v] for k, v in after.items() if before[k] != v}


def pair_turn(session, text):
    """Apply both values atomically, including during ordinary dialog11 replay."""
    state = deepcopy(session)
    q = state["request"]
    changes = {}
    try:
        parts = dialog10.clean(text).split()
        require(
            len(text) <= 512 and len(parts) == 6 and parts[:2] == ["set", "pair"],
            "Use set pair FIELD MM FIELD MM.",
        )
        require(not state["pending"], "Resolve the pending question first.")
        _, _, a, x, b, y = parts
        require(
            a != b and {a, b} <= q["parameters"].keys(), "Name two distinct independent parameters."
        )
        values = {a: dialog10.length(x), b: dialog10.length(y)}
        trial = changed(q, values)
        result = repair7.verify(trial)
        if not result["ok"]:
            raise ValueError(result["reason"])
        changes = differences(affine.expand_parameters(q), affine.expand_parameters(trial))
        state["undo"].append(dict(request=q, focus=state["focus"]))
        state.update(
            request=trial,
            focus=a,
            status="applied",
            reply=f"{a} = {values[a]} mm, {b} = {values[b]} mm. Review the resulting design.",
        )
    except (ValueError, ArithmeticError, RuntimeError) as exc:
        state.update(status="refused", reply=str(exc))
    state["history"].append(
        dict(
            text=text,
            command=text,
            route="pair",
            trace={},
            status=state["status"],
            reply=state["reply"],
            changed_mm={k: v[1] for k, v in changes.items()},
            request_sha256=graph_digest(state["request"]),
        )
    )
    return state


def allowance(value):
    try:
        if Decimal(str(value)).is_zero():
            return Fraction(0)
    except InvalidOperation:
        pass
    return Fraction(repair11.distance(value))


def grid(original, a, requested, b, tol, extra, step):
    n, m = tol // step, extra // step
    require(
        1 < (2 * n + 1) * (2 * m + 1) <= LIMIT,
        f"Choose a nontrivial grid of at most {LIMIT} points including the center.",
    )
    x, y = Fraction(str(requested)), Fraction(str(original[b]))
    require(abs(y) <= 100000, "Second value is out of range.")
    # Integer squared distances avoid floating point tie errors. The center has
    # already failed. Never silently abandon the edit and only change its neighbor.
    offsets = sorted(
        (i * i + j * j, i, j)
        for i in range(-n, n + 1)
        if float(x + i * step) != original[a]
        for j in range(-m, m + 1)
        if i or j
    )
    return [(r, {a: float(x + i * step), b: float(y + j * step)}) for r, i, j in offsets]


def rejection(graph, trial):
    # This search changes scalar drivers only. The compiler emits the same symbolic
    # guards at every point, including circle/corner distances and linked dimensions.
    # Saved overrides take precedence over the proposed nominal values.
    candidate = graph | dict(parameters=trial["parameters"])
    for i, edit in enumerate([None, *trial.get("edits", [])]):
        try:
            design.validate_edits(candidate, edit)
        except ValueError as exc:
            return f"{'nominal' if not i else f'edit {i}'}: {exc}"
    return None


def suggest(state, second_field, tolerance, secondary_tolerance, step):
    """Return all nearest ties on the permitted grid without changing the conversation."""
    require(state.get("version") == 11, "Use a reviewed Gen-11 compatible session.")
    a, failed = repair11.rejected_target(state)
    b = second_field
    q = state["request"]
    require(
        isinstance(b, str) and b != a and b in q["parameters"],
        "Choose a different independent parameter as the second field.",
    )
    x = failed["parameters"][a]
    tol, extra, spacing = (
        allowance(tolerance),
        allowance(secondary_tolerance),
        Fraction(repair11.distance(step)),
    )
    points = grid(q["parameters"], a, x, b, tol, extra, spacing)
    graph = unified_geometry.compile_graph(q)
    require(not graph["metadata"].get("degrees"), "Use millimetre parameters.")
    failure = repair7.verify(failed)
    require(not failure["ok"], "The proposed solid is valid. Review the wording first.")
    before = affine.expand_parameters(q)
    attempts, choices = [], []
    reasons = Counter()
    best = None
    uncertain = failure["stage"] != "constraints"
    for radius, values in points:
        if best is not None and radius > best:
            break
        trial = changed(q, values)
        reason = rejection(graph, trial)
        if reason:
            reasons[reason] += 1
            continue
        result = repair7.verify(trial)
        attempts.append(dict(values_mm=values, **result))
        if not result["ok"]:
            uncertain |= result["stage"] != "constraints"
            continue
        best = radius
        command = "set pair " + " ".join(f"{k} {Decimal(str(v)):f}" for k, v in values.items())
        choices.append(
            dict(
                values_mm=values,
                distance_mm=sqrt(radius) * float(spacing),
                command=command,
                changed_mm=differences(before, affine.expand_parameters(trial)),
            )
        )
    return dict(
        method="pair",
        state_sha256=graph_digest(state),
        field=a,
        requested_mm=x,
        secondary_field=b,
        secondary_mm=q["parameters"][b],
        tolerance_mm=float(tol),
        secondary_tolerance_mm=float(extra),
        step_mm=float(spacing),
        failure=failure,
        grid_points=len(points),
        screened=sum(reasons.values()),
        rejections=dict(reasons),
        attempts=attempts,
        choices=choices,
        nearest_certified=bool(choices) and not uncertain,
        inconclusive=uncertain,
    )


def apply(state, report, index):
    """Require explicit one-based acceptance, fresh search, and a checked replayable turn."""
    from . import dialog11

    require(
        type(index) is int and 1 <= index <= len(report["choices"]), "Choose a listed alternative."
    )
    require(
        report.get("state_sha256") == graph_digest(state),
        "The conversation changed. Run /fit-pair again.",
    )
    fresh = suggest(
        state,
        report["secondary_field"],
        report["tolerance_mm"],
        report["secondary_tolerance_mm"],
        report["step_mm"],
    )
    require(fresh == report, "Alternatives changed. Run /fit-pair again.")
    choice = fresh["choices"][index - 1]
    result = dialog11.turn(state, choice["command"])
    require(
        result["status"] == "applied"
        and result["request"] == changed(state["request"], choice["values_mm"]),
        "Correction could not be reproduced. No change applied.",
    )
    return result
