"""Development-only gate calibration and paired Gen-61 opening/field accounting."""

from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from scipy.spatial.transform import Rotation

from formacad.data import readable
from formacad.eval import aligned_study, resolution, scan_frame
from formacad.kernel.axial_program import require
from formacad.solvers import gated_search, local_search, opening_choice, surface_fit, type_search


def edit_gate(before, after):
    require(len(before) == len(after) > 0, "unpaired results")
    gain = sum(not a and bool(b) for a, b in zip(before, after, strict=True))
    loss = sum(bool(a) and not b for a, b in zip(before, after, strict=True))
    p = binomtest(gain, gain + loss, 0.5, alternative="greater").pvalue if gain + loss else 1.0
    return dict(
        n=len(before),
        before=sum(before),
        after=sum(after),
        gain=gain,
        loss=loss,
        p=float(p),
        passed=bool(gain > loss and p <= 0.05 and 1000 * (gain - loss) >= 5 * len(before)),
    )


def _option(row, edits):
    fit = row["fit"]
    if "replay" in fit:
        return fit["replay"][gated_search.key(edits)]
    require(fit.get("failure"), "missing fit without a failure")
    if "failed_option" in row:
        require(not row["failed_option"]["verified"], "failed fit cannot verify a return")
        return row["failed_option"]
    return dict(exact=0, complete=0, mandatory=[], uncertain=[], verified=False)


def _decide(option, names):
    return aligned_study.decision(option["verified"], opening_choice.questions(option, names))


def _question_gate(options, names, candidate):
    other = set(names) - {candidate}
    returned = []
    held = []
    for option in options:
        if _decide(option, other) != "return":
            continue
        dest = returned if _decide(option, other | {candidate}) == "return" else held
        dest.append(int(option["complete"]))
    a, b = sum(returned), sum(held)
    n, m = len(returned), len(held)
    return dict(
        returned=n,
        complete=a,
        held=m,
        held_complete=b,
        passed=bool(n and m and 100 * (a * m - b * n) >= 15 * n * m),
    )


def select_edits(rows):
    require(
        len(rows) == 1000
        and len({r["sha"] for r in rows}) == 1000
        and all(r["panel"] == "dev" and r["origin"] == "learned" for r in rows)
        and len({r["weights"] for r in rows}) == 1
        and rows[0]["weights"],
        "1000 distinct learned development drafts from one checkpoint required",
    )
    edits, gates = [], {}
    for kind in opening_choice.EDITS:
        gates[kind] = edit_gate(
            [_option(r, edits)["exact"] for r in rows],
            [_option(r, [*edits, kind])["exact"] for r in rows],
        )
        if gates[kind]["passed"]:
            edits.append(kind)
    options = [_option(r, edits) for r in rows]
    valid = []
    for names in gated_search.subsets(opening_choice.QUESTIONS):
        question_gates = {q: _question_gate(options, names, q) for q in opening_choice.QUESTIONS}
        if all(question_gates[q]["passed"] for q in names):
            valid.append(
                (
                    len(names),
                    sum(_decide(o, names) == "return" for o in options),
                    names,
                    question_gates,
                )
            )
    _, _, names, question_gates = max(valid, key=lambda x: x[:2])
    return dict(edits=edits, questions=list(names), gates=gates, question_gates=question_gates)


def type_changes(truth, before, after, pitch):
    """One typed operation per group, matching the auditor's opening denominator."""
    if truth is None:
        return {}

    def instances(code):
        return readable.split(code)[1] if code else []

    left = instances(truth)
    old, new = [resolution._matches(left, instances(draft)) for draft in (before, after)]
    out = defaultdict(Counter)
    for i, group in enumerate(left):
        row = group[0]
        key = (
            opening_choice.family(row[0])
            + "/"
            + opening_choice.bin_px(opening_choice.width(row) / pitch)
        )
        a = i in old and old[i][0] == row[0]
        b = i in new and new[i][0] == row[0]
        out[key].update(
            n=1, before=int(a), after=int(b), fixed=int(b and not a), broke=int(a and not b)
        )
    return dict(out)


def small_flip_changes(truth, fit, edits, pitch):
    """Fixed and broken types attributable to executed five-kind comparisons only.

    Compare against the same matched truth operation before the flip; count
    each pattern as one decision. Unmatched predictions cannot fix a type.
    """
    if not truth or "replay" not in fit:
        return {}
    selected = fit["replay"][gated_search.key(edits)]
    flipped = {a["index"]: a["action"] for a in selected["actions"]}
    records = {r["index"]: r for r in fit["small"] if "action" in r}
    actual = readable.split(truth)[1]
    blocks = list(surface_fit._blocks(fit["continuous"]))
    predicted = [block for _, block in blocks]
    matches = resolution._matches(actual, predicted)
    expected = {id(row): actual[i][0] for i, row in matches.items()}
    out = defaultdict(Counter)
    for i, block in blocks:
        if i not in records or flipped.get(i) != records[i]["action"]:
            continue
        record = records[i]
        target = expected.get(id(block[0]))
        if target is None:
            out["unmatched/" + record["size"]].update(flips=1)
            continue
        key = (
            opening_choice.family(target[0])
            + "/"
            + opening_choice.bin_px(opening_choice.width(target) / pitch)
        )
        old, new = block[0][0] == target[0], record["winner"] == target[0]
        out[key].update(flips=1, fixed=int(new and not old), broke=int(old and not new))
    return dict(out)


def _field_map(truth, code):
    """Benchmark canonical frames and typed minimum-cost assignment, with indices."""
    if not code:
        return {}
    try:
        diff = scan_frame.errors(truth, code)
    except (ValueError, KeyError, TypeError, IndexError, ArithmeticError):
        return {}
    if diff is None:
        return {}
    reference, fitted = (scan_frame._for_matching(c) for c in (truth, code))
    result = {}
    result[("yaw.angle", len(reference) - 2)] = (
        reference[-2][1],
        fitted[-2][1],
        len(fitted) - 2,
        1,
    )

    def groups(rows):
        out = defaultdict(list)
        for i, block in surface_fit._blocks(rows):
            row = block[0]
            if row[0] not in ("countersink", "through"):
                continue
            key = (
                row[0],
                row[1],
                bool(row[5]) if row[0] == "countersink" else None,
                tuple(block[1][:2]) if len(block) > 1 else (),
            )
            values = [*row[2:], *(block[1][2:] if len(block) > 1 else [])]
            out[key].append((i, values))
        return out

    a, b = map(groups, (reference, fitted))
    for key, group in a.items():
        others = b[key]
        x, y = [np.array([v for _, v in g]) for g in (group, others)]
        ii, jj = linear_sum_assignment(np.abs(x[:, None] - y[None]).sum(2))
        for expected, matched in zip(ii, jj, strict=True):
            i, k = group[expected][0], others[matched][0]
            fields = (
                ((7, "shoulder"),)
                if key[0] == "countersink"
                else ((4, "diameter"), (2, "x"), (3, "y"))
            )
            for j, field in fields:
                result[(key[0] + "." + field, i)] = (reference[i][j], fitted[k][j], k, j)
    return result


def _zero_yaw(code):
    if code[-2] == ["yaw", 0.0]:
        code = code[:-2] + code[-1:]
    return code


def _reference_pose(truth, seed):
    source, triangles = readable.sample(seed[1])
    matrix, shift = scan_frame.pose(triangles, seed)
    require(scan_frame.label(source, matrix, shift) == truth, "wrong development control")
    rotation = Rotation.from_matrix(matrix)
    _, _, z, w = rotation.as_quat()
    twist = Rotation.from_rotvec([0.0, 0.0, -2 * np.arctan2(z, w)])
    return (rotation * twist).as_euler("xyz", degrees=True).tolist()


def numeric_diagnosis(truth, raw, info, obs, seed=None):
    """Run on development after fitting. Correct-one-coordinate probes never return to inference.

    An observable coordinate whose supplied correction fails to improve the
    residual can be confounded by other errors. Report it unresolved instead
    of assigning an unsupported physical cause.
    """
    out = []
    diag = info.get("diagnostics")
    if not truth or not diag:
        return out
    old = diag["before"]
    fields = _field_map(truth, old)
    updated = _field_map(truth, info["continuous"])
    initial = _field_map(truth, raw)
    candidates = [_field_map(truth, item["code"]) for item in diag["baseline_trials"]]
    scene = type_search.Scene(obs)
    ranking, _ = opening_choice.partitions(scene.fit)
    base = None
    clean = None
    for key, (target, value, k, j) in fields.items():
        name, _ = key
        before = abs(value - target)
        if key not in updated:
            out.append(dict(field=name, unpaired=1))
            continue
        after = abs(updated[key][1] - target)
        row = dict(
            field=name,
            before=before,
            after=after,
            miss=int(before > 1),
            fixed=int(before > 1 >= after),
            broke=int(after > 1 >= before),
        )
        out.append(row)
        if before <= 1:
            continue
        if any(key in c and abs(c[key][1] - target) <= 1 for c in candidates):
            row["cause"] = "fit_rejected"
            continue
        # Probe the exact error with the rest of the original fitted numbers fixed.
        # This is not a claim about physical observability in every possible pose.
        try:
            if base is None:
                normalized = scan_frame._for_matching(old)
                base = scene.render(scan_frame.canonical(old), diag["baseline_tilt"])
            trial = deepcopy(normalized)
            trial[k][j] = target
            probe = scene.render(_zero_yaw(trial), base.tilt)
            evidence = local_search.compare(
                scene.depth, scene.seen, base.image, probe.image, ranking
            )
            fitting = local_search.compare(
                scene.depth, scene.seen, base.image, probe.image, scene.fit
            )
        except Exception as exc:
            row.update(cause="unresolved", probe_failure=type(exc).__name__)
            continue
        row.update(
            held_rays=evidence["n"], held_margin=evidence["margin"], fit_margin=fitting["margin"]
        )
        if not evidence["n"]:
            row["cause"] = "not_observable"
        elif (
            key in initial
            and abs(initial[key][1] - target)
            > (14 if name.endswith("shoulder") else 0 if name == "yaw.angle" else 4) + 1
        ):
            row["cause"] = "bad_start"
        elif evidence["margin"] > 0 and probe.cost < base.cost:
            row["cause"] = "wrong_minimum"
        else:
            row["cause"] = "unresolved"
            # Position, pilot, mouth and shoulder may share a minimum. A
            # single-coordinate rescue can point in the wrong direction.
            if name != "yaw.angle":
                reference = scan_frame._for_matching(truth)
                joint = deepcopy(normalized)
                joint[k] = reference[key[1]].copy()
                try:
                    alternate = scene.render(_zero_yaw(joint), base.tilt)
                    votes = local_search.compare(
                        scene.depth, scene.seen, base.image, alternate.image, ranking
                    )
                    row.update(
                        joint_held_margin=votes["margin"],
                        joint_fit_improved=alternate.cost < base.cost,
                    )
                    if votes["margin"] > 0 and alternate.cost < base.cost:
                        row.update(cause="wrong_minimum", evidence="joint_cut_rescue")
                except Exception as exc:
                    row["joint_failure"] = type(exc).__name__
            if row["cause"] == "unresolved" and seed is not None:
                # This visibility control uses only development labels AFTER
                # the solver has returned. Supply its true residual tilt and
                # other dimensions to isolate this one parameter.
                try:
                    if clean is None:
                        clean = scene.render(
                            scan_frame.canonical(truth), _reference_pose(truth, seed)
                        )
                    altered = scan_frame._for_matching(truth)
                    altered[key[1]][j] = value
                    wrong = scene.render(_zero_yaw(altered), clean.tilt)
                    votes = local_search.compare(
                        scene.depth, scene.seen, wrong.image, clean.image, ranking
                    )
                    row.update(supplied_rays=votes["n"], supplied_margin=votes["margin"])
                    if not votes["n"] or votes["margin"] <= 0:
                        row.update(
                            cause="not_observable", evidence="supplied_control_no_preference"
                        )
                except Exception as exc:
                    row["supplied_control_failure"] = type(exc).__name__
    return out


def paired_fields(diagnostics):
    totals = defaultdict(Counter)
    for rows in diagnostics:
        for r in rows:
            tally = totals[r["field"]]
            if r.get("unpaired"):
                tally.update(unpaired=1)
                continue
            tally.update(
                n=1,
                before=r["miss"],
                after=int(r["after"] > 1),
                fixed=r["fixed"],
                broke=r["broke"],
                before_error=r["before"],
                after_error=r["after"],
            )
            if "cause" in r:
                tally[r["cause"]] += 1
    return dict(totals)
