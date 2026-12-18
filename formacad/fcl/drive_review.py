"""Offline, advisory FCL/0.33 transmission review. No execution or inference.

The default route enumerates named components locally. Passing a proposals
dictionary instead restricts the new proofs to the supplied FCL/0.32 packets.
A nominal constraint can eliminate a reading, never choose it for the user.
"""

import copy
from itertools import product

from . import component_proposals as previous
from . import conversation, dimensions, drive_paths, geometry, partial
from .decision import FAIL
from .feasible import BOUNDS
from .followup import _rows
from .spec import FIELDS, Design, require
from .transmission import FAMILY


def _resolve(text, proposals, two_gears):
    # Reuse the frozen reader's guarded path, including packet validation.
    plan, proof = previous._resolve(text, proposals, proposals is None)
    if plan is not None:
        return plan, proof
    prior = partial._collect(text, None)
    try:
        candidate, proof = drive_paths.bind(text, proposals, two_gears=two_gears)
        before = partial._render(prior, ())
        after = partial._render(candidate, ())
        rows = _rows(after)
        for field in before["fields"]:
            if "suggestion" in field:
                require(
                    all(
                        rows[field["field"]].get(k) == v
                        for k, v in field.items()
                        if k != "evidence"
                    )
                )
        require(
            not any(r["state"] in {"inconsistent", "conflict", "disputed"} for r in rows.values())
        )
        for role in ("driver", "driven"):
            require(rows[role].get("suggestion") == proof[role]["count"])
            require(rows[role]["sentence"] == proof[role]["sentence"])
        return candidate, proof
    except FAIL:
        return prior, None


def _trial(plan, answers, view, path):
    """Distinguish a known constraint violation from an unverified reading."""
    facts = [*plan.facts, *(a for group in answers + path for a in group)]
    values = {a.field: a.value for a in facts}
    require(len(values) == len(facts) and set(values) == set(FIELDS[FAMILY]))
    design = Design(FAMILY, tuple((k, values[k]) for k in FIELDS[FAMILY]))
    failures = [
        name
        for name, margin, strict, _ in geometry._constraints(FAMILY, design.resolve())
        if margin < 0 or (strict and margin == 0)
    ]
    if failures:
        return dict(violations=failures)
    # A programming error, unsupported geometry or other unresolved evidence
    # cannot serve as evidence against the user's intended convention.
    nominal = geometry.inspect_design(design)
    after = partial._render(plan, answers + path)
    partial._stable(view, after, path)
    require(not after["open_fields"] and not after["unresolved_sentences"] and not after["waiting"])
    effects = {
        k: nominal["derived"][k]["value"] for k in ("bore", "keyway_width", "radial_clearance")
    }
    return dict(violations=[], dimensions_mm=effects)


def _check(plan, answers, view, pending):
    choice = pending[-1]
    require(choice.field == "gap" and len(pending) <= 2)
    require(not plan.book.warnings and not plan.book.unexplained and not plan.book.withheld)
    require(not dimensions._SCOPE.search(plan.text))
    require(not any(r["state"] in {"inconsistent", "conflict", "disputed"} for r in view["fields"]))
    checks = {}
    for basis, group in choice.options():
        trials = [
            _trial(plan, answers, view, prefix + (group,))
            for prefix in product(*(c.alternatives for c in pending[:-1]))
        ]
        # Never settle even one role from fit feasibility. The available
        # conventions and their fit consequences must be order-independent.
        require(all(trial == trials[0] for trial in trials))
        checks[basis] = dict(total_mm=group[0].value, **trials[0])
    feasible = [name for name, trial in checks.items() if not trial["violations"]]
    return dict(feasible=feasible, alternatives=checks, limits=geometry.LIMITS)


def _explain(name, trial):
    basis = "a per-side value" if name == "per_side" else "the total"
    prefix = f"Reading the gap as {basis} gives {trial['total_mm']} mm total."
    reasons = []
    for violation in trial["violations"]:
        key, _, rule = violation.partition(" ")
        if rule in ("lower bound", "upper bound"):
            low, high = BOUNDS[FAMILY][FIELDS[FAMILY].index(key)]
            reasons.append(f"{key} between {low} and {high} mm")
        else:
            reasons.append(violation)
    return prefix + " The nominal checks require " + " and ".join(reasons)


def _clarify(plan, answers, view):
    pending = plan.choices[len(answers) :]
    if not pending or pending[-1].field != "gap":
        return view
    try:
        check = _check(plan, answers, view, pending)
    except FAIL:
        # Keep the older incomplete-input safeguards. No nominal verdict.
        return view
    view["fit_check"] = check
    view["warnings"] = []  # _check requires a clean source ledger.
    choice = pending[-1]
    index = choice.alternatives[0][0].sentence
    feasible = check["feasible"]
    explanations = [
        _explain(name, trial)
        for name, trial in check["alternatives"].items()
        if trial["violations"]
    ]
    if not feasible:
        view["question"] = None
        view["warnings"].append(
            dict(
                sentence=index,
                reason="Neither fit convention works. "
                + ". ".join(explanations)
                + ". Revise the dimensions and start again.",
            )
        )
    elif len(pending) > 1:
        q = pending[0].question([c.field for c in pending])
        q["support"] = sorted({a.sentence for a in pending[0].alternatives[0]})
        view["question"] = q
    else:
        q = choice.question(["gap", *partial._affected(plan, "gap")])
        if len(feasible) == 1:
            basis = feasible[0]
            q["options"] = [option for option in q["options"] if option["convention"] == basis]
            total = q["options"][0]["gap"]
            stated = choice.alternatives[0][0].term
            reading = f"{stated} mm per side" if basis == "per_side" else f"{stated} mm in total"
            q["prompt"] = (
                f"{explanations[0]}. Did you mean {reading}? "
                f"Confirm to apply {total} mm across both the bore diameter and the keyway width, "
                "or revise the request and start again."
            )
        view["question"] = q
    return view


def review(text, proposals=None, *, two_gears=False):
    """Set two_gears only for a confirmed, closed pair with opposite roles."""
    require(type(two_gears) is bool)
    if conversation._family(text) != FAMILY:
        return partial.review(text)
    plan, proof = _resolve(text, proposals, two_gears)
    view = _clarify(plan, (), partial._present(plan, ()))
    if proof:
        view["component_proof"] = proof
    return view


class Session(partial.Session):
    """Use the same guarded release for the first turn and all later turns."""

    def __init__(self, *, two_gears=False):
        super().__init__()
        require(type(two_gears) is bool)
        self._two_gears = two_gears

    def start(self, text, proposals=None):
        self._pending = self._proof = None
        if conversation._family(text) != FAMILY:
            return super().start(text)
        plan, self._proof = _resolve(text, proposals, self._two_gears)
        return self._publish(plan, (), partial._present(plan, ()))

    def _publish(self, plan, answers, view):
        view = _clarify(plan, answers, view)
        if self._proof:
            view["component_proof"] = copy.deepcopy(self._proof)
        return super()._publish(plan, answers, view)

    def reply(self, answer):
        # The underlying frozen plan retains both branches for audit. Enforce
        # the displayed subset against the private copy, even on forged input.
        if isinstance(self._pending, tuple):
            _, _, before = self._pending
            if before["question"]["field"] == "gap" and "fit_check" in before:
                if (
                    type(answer) is not dict
                    or answer.get("value") not in before["fit_check"]["feasible"]
                ):
                    self._pending = None
                    raise ValueError("unavailable fit convention")
        return super().reply(answer)
