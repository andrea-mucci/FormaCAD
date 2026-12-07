"""Size and score a paired two-capture height study. Print aggregates only."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import beta, binom, binomtest

from formacad.data import camera, private_io
from formacad.solvers import end_height

EFFECT = 0.10
CONDITIONS = ("initial", "repeat", "partial", "motion", "bias", "pose")


def interval(count, total):
    # Two marginal 97.5% intervals cover both discordance probabilities with >=95%.
    return (
        float(beta.ppf(0.0125, count, total - count + 1)) if count else 0.0,
        float(beta.ppf(0.9875, count + 1, total - count)) if count < total else 1.0,
    )


def paired(wins, losses, total):
    if min(wins, losses, total - wins - losses) < 0 or total == 0:
        raise ValueError("invalid paired counts")
    low, high = interval(wins, total)
    other_low, other_high = interval(losses, total)
    return dict(
        wins=wins,
        losses=losses,
        gain=(wins - losses) / total,
        interval95=[low - other_high, high - other_low],
        p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
        useful=low - other_high > EFFECT,
    )


def plan(discordant, total):
    if not 0 <= discordant <= total or total < 12:
        raise ValueError("need at least twelve independent pilot groups")
    rate = max(
        EFFECT,
        float(beta.ppf(0.95, discordant + 1, total - discordant)) if discordant < total else 1.0,
    )
    # Given k discordances, reject for either exact tail <= .025 under p=.5.
    k = np.arange(2001)
    cutoff = binom.ppf(0.025, k, 0.5).astype(int)
    cutoff -= binom.cdf(cutoff, k, 0.5) > 0.025
    positive = (1 + EFFECT / rate) / 2
    rejection = binom.cdf(cutoff, k, positive) + binom.sf(k - cutoff - 1, k, positive)
    for n in range(24, len(k), 2):
        power = float(binom.pmf(k[: n + 1], n, rate) @ rejection[: n + 1])
        if power >= 0.8:
            return dict(required=n, assumed_discordance=rate, power=power, effect=EFFECT)
    raise ValueError("planning range exhausted")


def box(obs):
    front, rear = (obs[p + "depth_mm"][2][obs[p + "mask"][2]] for p in camera.VIEWS)
    return np.percentile(front, 99) - np.percentile(rear, 1)


def methods():
    return dict(
        box=box,
        robust_span=lambda obs: camera.measure(obs)[0][2],
        planes=lambda obs: end_height.measure(obs)["height_mm"],
        reviewed=lambda obs: end_height.review(obs)["height_mm"],
    )


def score(row):
    truth, bound = row["height_mm"], row["uncertainty_mm"]
    known = truth is not None and bound is not None
    result = {}
    for condition in CONDITIONS:
        obs = row["captures"][condition]
        if obs is not None:
            camera.validate_observation(obs)
            obs = {key: obs[key] for key in camera.CAMERA_FIELDS}
        result[condition] = {}
        for key, method in methods().items():
            value = None
            if obs is not None:
                try:
                    value = float(method(obs))
                except ValueError:
                    pass
            error = abs(value - truth) if known and value is not None else None
            result[condition][key] = dict(
                value=value, error=error, passed=error is not None and error + bound <= 0.5
            )
    return dict(binding=row["evidence_sha256"], known=known, results=result)


def operating(rows):
    errors = [r["error"] for r in rows if r["error"] is not None]
    returned = sum(r["value"] is not None for r in rows)
    passed = sum(r["passed"] for r in rows)
    return dict(
        returned=returned,
        passed=passed,
        unverified=returned - len(errors),
        conditional_mae_mm=float(np.mean(errors)) if errors else None,
        coverage=returned / len(rows),
        unconfirmed_fraction=1 - passed / returned if returned else None,
    )


def summary(rows):
    total = len(rows)
    flags = {
        key: [all(r["results"][c][key]["passed"] for c in CONDITIONS[:2]) for r in rows]
        for key in methods()
    }
    delta = Counter(int(a) - int(b) for a, b in zip(flags["planes"], flags["box"], strict=True))
    return dict(
        attempted=total,
        missing_reference=sum(not r["known"] for r in rows),
        both={k: sum(v) for k, v in flags.items()},
        paired=paired(delta[1], delta[-1], total),
        conditions={
            c: {key: operating([r["results"][c][key] for r in rows]) for key in methods()}
            for c in CONDITIONS
        },
    )


def evaluate(panel, *, pilot, required=None):
    rows = []
    creators = set()
    families = set()
    for row in panel:
        if row["creator"] in creators or row["split"] != ("pilot" if pilot else "confirmation"):
            raise ValueError("reused group or wrong split")
        creators.add(row["creator"])
        families.add(row["family"])
        rows.append(score(row))
    if len(families) < 2 or (not pilot and len(rows) != required):
        raise ValueError("incomplete panel")
    result = summary(rows)
    result["families"] = len(families)
    if pilot:
        counts = result["paired"]
        result.update(plan(counts["wins"] + counts["losses"], len(rows)))
        required = result["required"]
    return dict(required=required, rows=rows), result


def physical(panel, *, pilot, required=None):
    from formacad.data import specimens

    evidence, result = evaluate(panel, pilot=pilot, required=required)
    complete = sum(
        row["height_mm"] is not None
        and all(row["captures"][key] is not None for key in CONDITIONS[:2])
        for row in panel
    )
    result.update(
        paired_reference_available=complete,
        missing_interior=sum(row["interior"] is None for row in panel),
    )
    # Failed attempts still count, but an uninformative pilot cannot authorize confirmation.
    if pilot and complete < 12:
        for key in ("assumed_discordance", "power", "effect"):
            result.pop(key)
        result["required"] = evidence["required"] = None
    evidence["protocol"] = hashlib.sha256(
        b"".join(
            Path(source).read_bytes()
            for source in (__file__, specimens.__file__, camera.__file__, end_height.__file__)
        )
    ).hexdigest()
    return evidence, result


def main():
    from formacad.data.specimens import load_panel, private

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "confirm"])
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        required = None
        if args.stage == "confirm":
            if not args.plan or not args.pilot:
                raise ValueError
            baseline = physical(load_panel(args.pilot), pilot=True)
            private_io.study_results(args.plan, *baseline, verify=True)
            required = baseline[0]["required"]
        elif args.plan or args.pilot:
            raise ValueError
        panel = load_panel(args.panel, prior=args.pilot, plan=args.plan)
        evidence, result = physical(panel, pilot=args.stage == "pilot", required=required)
        if args.verify:
            private(args.output)
        else:
            private_io.private_output(args.output)
        private_io.study_results(args.output, evidence, result, verify=args.verify)
        print(json.dumps(result, allow_nan=False))
    except Exception:
        parser.error("private panel, plan or replay failed validation")


if __name__ == "__main__":
    main()
