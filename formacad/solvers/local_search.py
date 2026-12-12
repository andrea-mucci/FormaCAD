"""Symmetric local evidence for scan-frame edits. Only the checkerboard fits numbers.

The other colour judges changes. All alternatives start from the same continuous
program, with the other operations and registration fixed. Changes must beat
both a freshly refitted incumbent and the unchanged draft.
"""

from copy import deepcopy
import math

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from formacad.data import camera, readable
from formacad.kernel import program
from formacad.kernel.axial_program import require
from formacad.kernel.deadline import bounded
from formacad.solvers import program_fit, surface_fit, type_search


def compare(actual, seen, left, right, held):
    """Signed relative improvement. A zero denominator or invisible change is a tie."""
    a, ma = left
    b, mb = right
    use = held & ((ma != mb) | (ma & mb & (abs(a - b) > 0.05)))

    def error(depth, mask):
        gap = np.where(mask != seen, 3.0, np.where(mask, np.minimum(abs(depth - actual), 3.0), 0.0))
        return float(gap[use].mean()) if use.any() else 0.0

    old, new = error(a, ma), error(b, mb)
    return dict(n=int(use.sum()), old=old, new=new, margin=(old - new) / max(old, new, 1e-12))


def _inverse(code, obs, tilt):
    """Represent rotation about the stock origin in surface_fit's camera-centred frame."""
    center = obs["center_mm"]
    move = np.asarray(code[-1][1:])
    before = Rotation.from_euler("xyz", tilt, degrees=True).inv().apply(move - center) + center
    return code[:-1] + [["move", *before.tolist()]]


def _fit_cut(scene, code, tilt, only=None):
    rows = surface_fit.cuts(
        _inverse(code, scene.obs, tilt),
        tilt,
        scene.obs,
        scene.depth,
        scene.seen,
        scene.fit,
        program_fit.images,
        only=only,
        wider=True,
    )
    return rows[:-1] + code[-1:]


def _fit_rim(scene, code, tilt, i):
    # The two kinds share an identical size interval and loss on fitting rays.
    points = surface_fit._cloud(scene.depth, scene.seen & scene.fit, float(scene.obs["pitch_mm"]))
    points = surface_fit._local(
        points, _inverse(code, scene.obs, tilt), scene.obs["center_mm"], tilt
    )
    half = code[0][program.SPEC[code[0][0]].index("height") + 1] / 2
    sign = 1 if code[i][1] == "top" else -1
    points = points[sign * points[:, 2] > half - code[i][2] - 5]
    rows = deepcopy(code)

    def loss(size):
        rows[i][2] = float(size)
        return float(np.log1p((surface_fit._stock(points, rows) / 0.35) ** 2).sum())

    size = code[i][2]
    fit = minimize_scalar(
        loss, bounds=(max(0.05, size - 4), size + 4), method="bounded", options={"xatol": 0.01}
    )
    rows[i][2] = float(fit.x) if fit.fun < loss(size) else size
    return rows


def refit(scene, code, tilt, i):
    if i is None:
        return scene.render(code, tilt)
    rows = (
        _fit_rim(scene, code, tilt, i)
        if code[i][0] in program.EDGES
        else _fit_cut(scene, code, tilt, i)
    )
    # If the refit is illegal, fail this comparison rather than giving one
    # arm different bounds or fitting its competitor on held observations.
    return scene.render(rows, tilt)


def pair(scene, base, left, right, action, i, *, held=None):
    def score(a):
        return compare(
            scene.depth, scene.seen, a.image, right.image, ~scene.fit if held is None else held
        )

    fair, unchanged = score(left), score(base)
    return dict(
        action=action,
        index=i,
        fair=fair,
        unchanged=unchanged,
        gain=min(fair["margin"], unchanged["margin"]),
        candidate=right.code,
    )


def propose(scene, base, *, eligible=None):
    """Largest connected fit residual. Through holes also admit paired empty rays.

    Diagonal adjacency connects the fitting colour without reading held pixels.
    Back-project at the entry surface, then estimate tool size and floor. Only
    the current rendering and observed fitting rays participate.
    """
    outer, mask = base.image
    pitch = float(scene.obs["pitch_mm"])
    missing = ~scene.seen & ~np.roll(scene.seen, 3, axis=0)
    signs = np.array([1, 1, 1, -1, -1, -1])[:, None, None]
    gap = signs * (outer - scene.depth)
    use = scene.fit & mask & ((scene.seen & (gap > 1)) | missing)
    regions = []
    for view, plane in enumerate(use):
        labels, n = ndimage.label(plane, np.ones((3, 3)))
        for k, count in enumerate(np.bincount(labels.ravel())[1:], 1):
            if count >= 12:
                regions.append((count, view, labels == k))
    if eligible is not None:
        regions = [r for r in regions if eligible(r[1], r[2])]
    if not regions:
        return
    _, view, region = max(regions, key=lambda item: item[0])
    face = ("right", "back", "top", "left", "front", "bottom")[view]
    select = np.zeros_like(mask)
    select[view] = region
    p = surface_fit._cloud(outer, select, pitch)
    p = surface_fit._local(
        p, _inverse(base.code, scene.obs, base.tilt), scene.obs["center_mm"], base.tilt
    )
    xy = np.delete(p, view % 3, axis=1)
    x, y = ((xy.min(0) + xy.max(0)) / 2).tolist()
    w, h = (np.ptp(xy, axis=0) + pitch).tolist()
    diameter = (w + h) / 2
    args = [face, x, y]
    empty = missing[select]
    depth = gap[select][~empty]
    if empty.mean() > 0.65:
        yield ["through", *args, diameter]
        return
    if not len(depth):
        return
    floor = float(np.quantile(depth, 0.9))
    if w / h > 1.18 or h / w > 1.18:
        yield ["pocket", *args, w, h, floor]
        if w > h:
            yield ["slot", *args, w, h, floor]
        if min(w, h) < 0.65 * max(w, h):
            return
    yield ["blind", *args, diameter, floor]
    yield ["point", *args, diameter, float(depth.max() + pitch / 2)]
    if abs(w / h - 1) < 0.18:
        yield ["pocket", *args, w, h, floor]
    if empty.mean() > 0.08 or np.ptp(depth) > 1.5:
        shoulder = float(np.quantile(depth, 0.3))
        pilot = 0 if empty.mean() > 0.08 else floor
        for kind in ("counterbore", "countersink"):
            yield [kind, *args, diameter * 0.55, pilot, diameter, shoulder]


def addition(scene, base, *, eligible=None):
    stock, groups, pose = readable.split(base.code)
    if len(groups) >= 8:
        return None
    prefix = stock + readable._flatten(groups)
    winner = None
    for row in propose(scene, base, eligible=eligible):
        try:
            candidate = refit(scene, prefix + [row] + pose, base.tilt, len(prefix))
        except Exception:
            continue
        if winner is None or candidate.cost < winner.cost:
            winner = candidate
    if winner is None:
        return None
    return pair(scene, base, base, winner, "add", len(prefix))


def comparisons(scene, base, *, rims=False, add=False, enabled=None, held=None, skip_siblings=()):
    code = base.code
    for i, row in enumerate(code):
        rim = row[0] in program.EDGES
        if not (rim and rims or row[0] in program.CUTS):
            continue
        changes = []
        end = i + 1
        if row[0] in type_search.SIBLING and i not in skip_siblings:
            trial = deepcopy(code)
            trial[i][0] = type_search.SIBLING[row[0]]
            changes.append(("rim" if rim else "sibling", trial))
        if not rim:
            if code[end][0] in program.PATTERNS:
                end += 1
                for n in (code[i + 1][1] - 1, code[i + 1][1] + 1):
                    if n <= 32:
                        trial = deepcopy(code)
                        trial[i + 1 : end] = (
                            [[code[i + 1][0], n, *code[i + 1][2:]]] if n > 1 else []
                        )
                        changes.append(("count", trial))
            changes.append(("remove", code[:i] + code[end:]))
        left = None
        for action, candidate in changes:
            if enabled is not None and action not in enabled:
                continue
            try:
                if left is None:
                    left = refit(scene, code, base.tilt, i)
                right = refit(scene, candidate, base.tilt, None if action == "remove" else i)
                result = pair(scene, base, left, right, action, i, held=held)
            except Exception:
                result = dict(action=action, index=i, failed=True)
            result["end"] = end
            yield result
    if add:
        result = addition(scene, base)
        if result:
            result["end"] = result["index"]
            yield result


def decide(code, records, m1, m2):
    """Combine non-overlapping edits. A weak subtype decision remains a question."""
    require(0 <= m1 <= 1 and 0 <= m2 <= 1, "invalid margins")
    choices, questions = {}, []
    for r in records:
        i = r["index"]
        margin = m1 if r["action"] == "sibling" else 0.1
        if r["action"] in ("sibling", "rim") and (
            r.get("failed")
            or abs(r["fair"]["margin"]) < m2
            or (r["fair"]["margin"] > margin and r["gain"] <= margin)
        ):
            questions.append(
                dict(index=i, kind=code[i][0], alternative=type_search.SIBLING[code[i][0]])
            )
        if r.get("failed") or r["gain"] <= margin:
            continue
        if i not in choices or r["gain"] > choices[i]["gain"]:
            choices[i] = r
    result = code.copy()
    actions = []
    for i, r in sorted(choices.items(), reverse=True):
        end = r["end"]
        candidate = r["candidate"]
        result[i:end] = candidate[i : len(candidate) - (len(code) - end)]
        actions.append(dict(index=i, action=r["action"]))
    # Keep deletion uncertainty visible and refer to original operation indices.
    return result, questions, actions


def cause(error):
    """Bounded public vocabulary. Never log exception messages containing paths."""
    for name in (
        "invalid tiers",
        "invalid opening",
        "invalid size",
        "invalid count",
        "invalid angle",
        "point longer than hole",
        "blind pilot too deep",
        "shoulder too deep",
        "ineffective cut",
        "slot major axis must exceed width",
        "expected one valid solid",
        "draft collapses stock",
    ):
        if str(error) == name:
            return name
    return "kernel or syntax"


def clamp(code):
    rows = deepcopy(code)
    for row in rows:
        op = row[0]
        for j, key in enumerate(program.SPEC[op], 1):
            if key == "angle" and row[j]:
                limit = 17 if op == "yaw" else 15
                row[j] = max(-limit, min(row[j], limit))
            elif key not in ("face", "count", "angle", "x", "y", "z", "dx", "dy") and not (
                key == "depth" and not row[j] and op in ("counterbore", "countersink")
            ):
                row[j] = max(0.01, min(row[j], 10000.0))
        if op == "revolve":
            row[3] = min(row[3], row[1] - 0.01)
            row[4] = min(row[4], row[2] - 0.01)
        elif op == "slot":
            row[5] = min(row[5], row[4] - 0.01)
        elif op in ("counterbore", "countersink"):
            row[6] = max(row[6], row[4] + 0.01)
            if row[5]:
                row[7] = min(row[7], row[5] - 0.01)
        elif op == "point":
            row[5] = max(row[5], 0.01 + row[4] / (2 * math.tan(math.radians(59))))
    return rows


def repair(code):
    """Keep raw failures in the denominator. Remove only a demonstrably failing cut."""
    try:
        program.build(code)
        return code, None, None
    except Exception as exc:
        reason = cause(exc)
    if not code:
        return None, "absent", None
    try:
        rows = clamp(code)
        stock, groups, pose = readable.split(rows)
        prefix = stock.copy()
        program.build(prefix + pose)
        removed = []
        for i, group in enumerate(groups):
            try:
                program.build(prefix + group + pose)
                prefix.extend(group)
            except Exception:
                removed.append(i)
        candidate = prefix + pose
        program.build(candidate)
        return candidate, reason, dict(clamped=rows != code, removed=removed)
    except Exception:
        return None, reason, None


def continuous(scene, code):
    """Lock yaw. A turned stock supplies no yaw information to exterior minimization.

    Keep pose-only, cut-only and wider stock fits. Rank on fitting rays so
    the opposite colour stays available for local comparisons. Verification still uses
    the original full-view checks.
    """
    tri = program.triangles(code)
    raw = scene.render(code, [0.0] * 3, tri)
    trials = [("unchanged", raw)]
    errors = []
    tilt = raw.tilt
    try:
        points = program_fit._points(
            scene.depth, scene.seen, scene.fit, float(scene.obs["pitch_mm"])
        )
        initial, angles = program_fit._align(code, tri, scene.obs, points, 6)
        exterior, tilt = surface_fit.exterior(
            code,
            initial,
            angles,
            scene.obs,
            scene.depth,
            scene.seen,
            scene.fit,
            scan_frame=True,
            lock_yaw=True,
            wider=True,
        )
        center = scene.obs["center_mm"]
        move = (
            Rotation.from_euler("xyz", tilt, degrees=True).apply(
                np.asarray(exterior[-1][1:]) - center
            )
            + center
        )
        exterior[-1][1:] = move.tolist()
        trials.append(("pose", scene.render(code, tilt, tri)))
        trials.append(("stock", scene.render(exterior, tilt)))
    except Exception as exc:
        errors.append("stock: " + cause(exc))
    # Fit the stock proposal and preserve the original placements as a distinct
    # cut-only starting point if stock fitting failed or moved another dimension.
    for name, draft in list(trials[-2:]):
        if name == "unchanged" and len(trials) > 1:
            continue
        if not any(row[0] in program.CUTS for row in draft.code):
            continue
        try:
            rows = _fit_cut(scene, draft.code, draft.tilt)
            trials.append((name + "+cuts", scene.render(rows, draft.tilt)))
        except Exception as exc:
            errors.append(name + "+cuts: " + cause(exc))
    name, choice = min(trials, key=lambda p: p[1].cost)
    return choice, dict(
        initial=raw.summary(),
        fit_error=bool(errors),
        fit_errors=errors,
        chosen=name,
        trials=[dict(name=n, code=d.code, score=d.summary()) for n, d in trials],
    )


def failure(code, reason=None):
    return code, dict(
        failure=reason or "failed",
        accepted=False,
        continuous=code,
        continuous_accepted=False,
        unresolved=[],
        comparisons=[],
        actions=[],
        repaired=False,
        raw_failure=reason,
        fit_error=True,
        fit_accepted=False,
        changed_type=False,
        tried=0,
    )


def _refine(code, obs, m1, m2, rims, add, discrete):
    start, reason, repair_log = repair(code)
    if start is None:
        return failure(code, reason)
    scene = type_search.Scene(obs)
    base, info = continuous(scene, start)
    records = list(comparisons(scene, base, rims=rims, add=add)) if discrete else []
    result, questions, actions = decide(base.code, records, m1, m2)
    selected = base
    if actions:
        try:
            selected = scene.render(result, base.tilt)
            # Combining individually successful edits can make the draft worse.
            win = compare(scene.depth, scene.seen, base.image, selected.image, ~scene.fit)
            require(win["margin"] > 0, "combined edits contradict scan")
        except Exception:
            selected = base
            actions = []
            questions.append(dict(kind="conflicting edits"))
    if repair_log and repair_log["removed"]:
        questions.append(dict(kind="invalid cut removed", indices=repair_log["removed"]))
    checked = scene.verify(base)
    info.update(
        continuous=base.code,
        continuous_accepted=checked,
        continuous_score=base.summary(),
        continuous_tilt=base.tilt,
        accepted=checked if selected is base else scene.verify(selected),
        final=selected.summary(),
        tilt_deg=selected.tilt,
        unresolved=questions,
        comparisons=records,
        actions=actions,
        changed_type=bool(actions),
        tried=len(records),
        repaired=repair_log is not None,
        repair=repair_log,
        raw_failure=reason,
        fit_accepted=selected.code != start,
    )
    return selected.code, info


def refine(code, obs, *, m1=0.1, m2=0.2, rims=False, add=False, timeout=180, discrete=True):
    """Run isolated. The caller must pass the oracle gates before enabling rims or additions."""
    camera.validate_observation(obs)
    require("negative_mask" in obs, "six views required")
    require(0 <= m1 <= 1 and 0 <= m2 <= 1, "invalid margins")
    try:
        return bounded(timeout, _refine, code, obs, m1, m2, rims, add, discrete)
    except (TimeoutError, RuntimeError) as exc:
        return failure(code, type(exc).__name__)


def tune(rows):
    """Development-only replay of proposal decisions, before the final build veto.

    Maximise exact typed structure, then reward a confident correct answer (+1)
    over a question (0) or an incorrect confident answer (-3). Prefer the
    auditor's starting margins in ties. The oracle-controlled actions retain
    their fixed 10% margin across all replays.
    """
    from formacad.eval import scan_frame

    rows = list(rows)
    require(rows and all(r["panel"] == "dev" for r in rows), "development rows required")

    def score(m1, m2):
        exact = utility = 0
        for row in rows:
            info = row["fit"]
            code = info.get("continuous")
            if not code or not info.get("continuous_score"):
                continue
            trial, questions, _ = decide(code, info["comparisons"], m1, m2)
            try:
                correct = scan_frame.errors(row["truth"], trial) is not None
            except Exception:
                correct = False
            exact += int(correct)
            if not questions:
                utility += 1 if correct else -3
        return exact, utility, -abs(m1 - 0.1) - abs(m2 - 0.2)

    grid = [
        (a, b)
        for a in (0.05, 0.1, 0.15, 0.2, 0.3)
        for b in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
        if a <= b
    ]
    m1, m2 = max(grid, key=lambda p: score(*p))
    return dict(m1=m1, m2=m2)
