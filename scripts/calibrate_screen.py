"""Calibrate capture-only screens on the confirmed model's learned development drafts."""

from collections import Counter, defaultdict
from math import isfinite

from formacad.inspect import scan_screen
from formacad.kernel.axial_program import require


def _cuts(rows, mode):
    complete = [r for r in rows if r["complete"] and _eligible(r, mode)]
    if not complete:
        return {}, 0
    # Strictly greater than the selected order statistic. Repeated scores at the
    # cutoff are retained, so at most floor(4% * n) complete returns are withheld.
    rank = len(complete) - len(complete) * 4 // 100 - 1
    return {
        k: sorted(float(r["screen"]["checks"][k]) for r in complete)[rank]
        for k in scan_screen.CHECKS
    }, len(complete)


def _eligible(row, mode):
    return row["screen"]["verifiers"][mode] == "pass" and not row["questions"]


def _blocked(row, thresholds):
    return any(row["screen"]["checks"][k] > threshold for k, threshold in thresholds.items())


def _scope(ordinary, scope, mode):
    thresholds, denominator = _cuts(ordinary, mode)
    returned = [r for r in scope if _eligible(r, mode)]
    wrong = [r for r in returned if not r["geometry_v3"]]
    auditor = {"s1": 0.4, "s4": 0.0}
    auditor_combo = dict(
        complete_withheld=sum(
            r["complete"] and _eligible(r, mode) and _blocked(r, auditor) for r in ordinary
        ),
        caught=sum(_blocked(r, auditor) for r in wrong),
        geometry_pass_withheld=sum(
            bool(r["geometry_v3"]) and _blocked(r, auditor) for r in returned
        ),
    )
    enabled = {}
    details = {}
    for name, threshold in thresholds.items():
        check = {name: threshold}
        catches = sum(_blocked(r, check) for r in wrong)
        lost = sum(r["complete"] and _eligible(r, mode) and _blocked(r, check) for r in ordinary)
        passed = bool(wrong and 2 * catches >= len(wrong) and 100 * lost <= 4 * denominator)
        details[name] = dict(
            threshold=threshold, complete_withheld=lost, caught=catches, enabled=passed
        )
        if passed:
            enabled[name] = threshold
    counts = defaultdict(Counter)
    for r in scope:
        cls = counts[r["panel"] + "/" + r["group"]]
        cls["attempts"] += 1
        if _eligible(r, mode):
            cls["returns"] += 1
            invalid = not r["geometry_v3"]
            cls["wrong"] += invalid
            if _blocked(r, enabled):
                cls["caught"] += invalid
                cls["geometry_pass_withheld"] += not invalid
            for name in thresholds:
                cls["caught_" + name] += invalid and _blocked(r, {name: thresholds[name]})
    for cls in counts.values():
        for key in (
            "returns",
            "wrong",
            "caught",
            "geometry_pass_withheld",
            *("caught_" + k for k in scan_screen.CHECKS),
        ):
            cls.setdefault(key, 0)
    return dict(
        thresholds=enabled,
        calibration_complete=denominator,
        candidates=details,
        auditor_combo=auditor_combo,
        scope_attempts=len(scope),
        scope_returns=len(returned),
        scope_wrong=len(wrong),
        classes=dict(sorted(counts.items())),
        combined_complete_withheld=sum(
            r["complete"] and _eligible(r, mode) and _blocked(r, enabled) for r in ordinary
        ),
    )


def _coverage(rows, mode, thresholds):
    verified = [r for r in rows if r["screen"]["verifiers"][mode] == "pass"]
    eligible = [r for r in verified if not r["questions"]]
    final = [r for r in eligible if not _blocked(r, thresholds)]
    return dict(
        complete=sum(r["complete"] for r in rows),
        verified=len(verified),
        verified_complete=sum(r["complete"] for r in verified),
        verified_wrong=sum(not r["geometry_v3"] for r in verified),
        returned_before_scope=len(eligible),
        complete_before_scope=sum(r["complete"] for r in eligible),
        returned=len(final),
        returned_complete=sum(r["complete"] for r in final),
    )


def verifier_gate(base, trial):
    complete = base["complete"]
    require(complete == trial["complete"], "different verifier denominators")
    return bool(
        complete
        and base["verified"]
        and trial["verified"]
        and 100 * (trial["verified_complete"] - base["verified_complete"]) >= 5 * complete
        and trial["verified_wrong"] * base["verified"] <= base["verified_wrong"] * trial["verified"]
        and trial["returned"]
        and 100 * trial["returned_complete"] >= 85 * trial["returned"]
    )


def _refusals(rows):
    groups = defaultdict(Counter)
    for r in rows:
        if not r["complete"]:
            continue
        noise = float(r["noise_mm"])
        dropout = float(r["dropout"])
        require(isfinite(noise) and 0 <= dropout <= 1, "invalid development conditions")
        noise_bin = next(
            (
                name
                for hi, name in [
                    (0.15, "<0.15"),
                    (0.25, "0.15-0.25"),
                    (0.35, "0.25-0.35"),
                    (0.42, "0.35-0.42"),
                ]
                if noise < hi
            ),
            ">=0.42",
        )
        dropout_bin = "<6%" if dropout < 0.06 else ("6-11%" if dropout < 0.11 else ">=11%")
        for key in ("all", "noise/" + noise_bin, "dropout/" + dropout_bin):
            groups[key][r["screen"]["verifiers"]["fixed"]] += 1
    return dict(sorted(groups.items()))


def select(ordinary_rows, scope_rows):
    """Parents bind the checkpoint and full input digests before passing the two row sets."""
    ordinary, scope = list(ordinary_rows), list(scope_rows)
    require(
        ordinary and scope and all(r["panel"] == "dev" for r in ordinary),
        "ordinary development panel required",
    )
    require(
        all(r["panel"].startswith("dev") and r["panel"] != "dev" and r["group"] for r in scope),
        "fresh scope development required",
    )
    for r in ordinary + scope:
        require(r["origin"] == "learned", "learned development drafts required")
        require(
            set(r["screen"]["checks"]) == set(scan_screen.CHECKS)
            and all(isfinite(x) and x >= 0 for x in r["screen"]["checks"].values())
            and set(r["screen"]["verifiers"]) == set(scan_screen.VERIFIERS),
            "missing screen evidence",
        )
    summaries = {}
    scopes = {}
    for mode in scan_screen.VERIFIERS:
        scopes[mode] = _scope(ordinary, scope, mode)
        summaries[mode] = _coverage(ordinary, mode, scopes[mode]["thresholds"])
    baseline = summaries["fixed"]
    selected = "fixed"
    for mode, stats in summaries.items():
        stats["gate"] = mode != "fixed" and verifier_gate(baseline, stats)
        if stats["gate"] and stats["verified_complete"] > summaries[selected]["verified_complete"]:
            selected = mode
    return dict(
        policy=dict(verifier=selected, thresholds=scopes[selected]["thresholds"]),
        verifier=summaries,
        mode_scopes=scopes,
        scope=scopes[selected],
        first_refusal_on_complete=_refusals(ordinary),
        attempts=len(ordinary),
    )
