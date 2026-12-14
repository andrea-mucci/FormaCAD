"""Gen-61 local fitting and evidence for edits on learned drafts.

The original checkerboard fits all candidates. Of the opposite colour, one in
four rays ranks numerical fits. The remaining rays decide structural edits.
No reference program or reference tessellation enters these operations.
"""

from copy import deepcopy
from itertools import combinations
import math
import time

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from formacad.data import camera, readable
from formacad.kernel.axial_program import require
from formacad.kernel.deadline import bounded
from formacad.solvers import (
    gated_search,
    local_search,
    precision,
    program_fit,
    surface_fit,
    tool_rays,
    type_search,
)

DRILLS = ("through", "blind", "point", "counterbore", "countersink")
STEPS = ("counterbore", "countersink")
EDITS = ("step_sibling", "bottom_sibling", "cross_family", "count", "remove")
QUESTIONS = ("small_type", "step_type", "bottom_type", "tiny_step")


def partitions(fit):
    y, x = np.indices(fit.shape)
    ranking = ~fit & ((x + y // 2) % 4 == 0)
    return ranking, ~fit & ~ranking


def width(row):
    if row[0] in STEPS:
        return row[6]
    if row[0] in ("slot", "pocket"):
        return min(row[4], row[5])
    return row[4]


def bin_px(size):
    return ("<4", "4-6", "6-8", "8-12", "12+")[sum(size >= n for n in (4, 6, 8, 12))]


def family(kind):
    if kind in STEPS:
        return "step"
    if kind in ("blind", "point"):
        return "flat/point"
    return kind


def action(left, right):
    if family(left) != family(right):
        return "cross_family"
    return "step_sibling" if left in STEPS else "bottom_sibling"


def _local_rays(rays, block, radius):
    centers = np.asarray([row[2:4] for row in readable.copies(block)])
    near = np.zeros(len(rays), dtype=bool)
    for xy in centers:
        near |= np.linalg.norm(rays[:, :2] - xy, axis=1) <= radius
    return np.ascontiguousarray(rays[near])


def _start(block, rays, span, pitch):
    """Common mouth, depth and traversed-ray evidence, regardless of competing kind."""
    row = block[0]
    mouth = width(row)
    inner = _local_rays(rays, block, max(mouth * 0.35, pitch / 2))
    hits = inner[np.isfinite(inner[:, 7]) & (inner[:, 7] > 0.75), 7]
    floor = float(np.quantile(hits, 0.9)) if len(hits) else max(2.0, min(span * 0.5, mouth))
    floor = min(span - 0.1, max(floor, 0.4))
    pilot = row[4] if row[0] in STEPS else mouth * 0.55
    shoulder = row[7] if row[0] in STEPS else (np.quantile(hits, 0.25) if len(hits) else floor / 2)
    shoulder = float(np.clip(shoulder, 0.1, floor - 0.1))
    # A missing entry pixel alone is dropout. _entry_rays counts a miss only
    # when the opposite view also misses, as in the original fitting procedure.
    pierced = bool(len(inner) and np.mean(np.isnan(inner[:, 7])) > 0.15)
    return mouth, floor, pilot, shoulder, pierced


def seeds(block, rays, span, pitch):
    """Initialize each legal kind by the same measurements, including the incumbent."""
    row = block[0]
    mouth, floor, pilot, shoulder, pierced = _start(block, rays, span, pitch)
    for kind in dict.fromkeys([*DRILLS, row[0]]):
        start = [kind, *row[1:4]]
        if kind == "through":
            start += [mouth]
        elif kind == "blind":
            start += [mouth, floor]
        elif kind == "point":
            depth = max(floor, mouth / (2 * math.tan(math.radians(59))) + 0.02)
            start += [mouth, depth]
        elif kind in STEPS:
            start += [pilot, 0 if pierced else floor, mouth, shoulder]
        else:
            start += [*row[4:6], floor]
        yield kind, [start, *block[1:]]


def _fit_block(rays, block):
    fields = list(surface_fit.variables(block))
    lo, hi = surface_fit._limits(block, fields)
    for j, (i, k, name) in enumerate(fields):
        if name in ("mouth", "shoulder"):
            lo[j], hi[j] = max(0.01, block[i][k] - 14), block[i][k] + 14
    return tool_rays.polish(rays, block, block, fields, lo, hi)


def _legal_depth(block, span):
    """Keep the one-dimensional depth bounds identical across fitting and ranking."""
    row = block[0].copy()
    kind = row[0]
    if kind == "through":
        return block
    j = 6 if kind in ("pocket", "slot") else 5
    if row[j]:
        row[j] = max(0.01, min(span - 0.02, row[j]))
    if kind in STEPS:
        row[6] = max(row[6], row[4] + 0.01)
        row[7] = min(row[7], (row[5] or span) - 0.005)
    if kind == "point":
        row[4] = min(row[4], (row[5] - 0.005) * 2 * math.tan(math.radians(59)))
    return [row, *block[1:]]


def tournament(kinds, comparisons):
    """Require a strict pairwise winner. Missing contestants, ties and cycles abstain."""
    if len(kinds) < 2:
        return None, 0.0
    for kind in kinds:
        margins = [comparisons.get((other, kind), 0.0) for other in kinds if kind != other]
        if min(margins) > 0:
            return kind, min(margins)
    return None, 0.0


def small(scene, base, i, block, held):
    start = time.monotonic()
    original = block[0][0]
    pitch = float(scene.obs["pitch_mm"])
    size = width(block[0]) / pitch
    kinds = tuple(dict.fromkeys([*DRILLS, original]))
    result = dict(
        index=i,
        end=i + len(block),
        original=original,
        tested=list(kinds),
        pixels=size,
        size=bin_px(size),
        winner=None,
        weak=True,
        failed_kinds=[],
    )
    try:
        rays, span = precision._entry_rays(scene, base, i)
        rays = _local_rays(rays, block, width(block[0]) / 2 + 10)
        require(len(rays), "no fitting rays")
        drafts = {}
        for kind, proposed in seeds(block, rays, span, pitch):
            # A legal geometry can have an illegal unconstrained minimizer.
            # Give every kind the same fitting-ray fallback. The untouched
            # rays are first consulted once every kind has a representative.
            initial = _legal_depth(proposed, span)
            choices = [initial]
            try:
                refined = _legal_depth(_fit_block(rays, initial), span)
                if refined != initial:
                    choices.insert(0, refined)
            except Exception:
                pass
            for block_candidate in choices:
                try:
                    trial = base.code.copy()
                    trial[i : i + len(block)] = block_candidate
                    drafts[kind] = scene.render(trial, base.tilt)
                    break
                except Exception:
                    continue
            if kind not in drafts:
                result["failed_kinds"].append(kind)
        pairs = {}
        evidence = []
        for left, right in combinations(drafts, 2):
            comparison = local_search.compare(
                scene.depth, scene.seen, drafts[left].image, drafts[right].image, held
            )
            pairs[left, right] = comparison["margin"]
            pairs[right, left] = -comparison["margin"]
            evidence.append(dict(left=left, right=right, **comparison))
        winner, weakest = tournament(kinds, pairs)
        result.update(winner=winner, nearest_margin=weakest, pairs=evidence, weak=weakest < 0.4)
        if winner and winner != original:
            # Record the untouched draft as a diagnostic. Both contenders
            # for the actual decision have received the same type-local fit.
            change = local_search.compare(
                scene.depth, scene.seen, base.image, drafts[winner].image, held
            )
            gain = pairs[original, winner]
            result.update(
                action=action(original, winner),
                candidate=drafts[winner].code,
                gain=gain,
                incumbent_margin=pairs[original, winner],
                unchanged_margin=change["margin"],
            )
            if gain <= 0.1:
                result["weak"] = True
    except Exception as exc:
        result["failure"] = type(exc).__name__
    result["seconds"] = time.monotonic() - start
    return result


def _turned_yaw(scene, draft, code):
    """Turned sides carry no azimuth. Fit asymmetric cuts by rotating the whole tessellation."""
    move = np.asarray(draft.code[-1][1:])
    tilt = Rotation.from_euler("xyz", draft.tilt, degrees=True).as_matrix()
    pivot = move - scene.obs["center_mm"]
    triangles = (draft.centered - pivot) @ tilt
    initial = code[-2][1]

    def cost(angle):
        rotation = Rotation.from_euler("z", angle - initial, degrees=True).as_matrix()
        centered = triangles @ rotation.T @ tilt.T + pivot
        image = program_fit._render(centered, scene.obs)
        worst, mean = program_fit._held_error(scene.depth, scene.seen, image, scene.fit)
        return mean + 0.01 * worst

    best, error = initial, draft.cost
    for grid in (np.linspace(-17, 17, 13), np.linspace(-2, 2, 9), np.linspace(-0.4, 0.4, 9)):
        angles = grid if grid[0] == -17 else best + grid
        for angle in angles:
            if -17 <= angle <= 17 and angle != 0:
                loss = cost(angle)
                if loss < error:
                    best, error = float(angle), loss
    if best == initial:
        return None
    rows = deepcopy(code)
    rows[-2][1] = best
    return rows


def _yaw(scene, draft):
    """Use prism faces or asymmetric turned-stock cuts to recover a frozen wrong yaw."""
    code = draft.code
    if code[-2][0] != "yaw":
        # A missing yaw instruction encodes the numerical coordinate zero.
        code = [*code[:-1], ["yaw", 0.0], code[-1]]
    if code[0][0] in ("revolve", "cylinder"):
        cuts = (block[0] for _, block in surface_fit._blocks(code))
        if not any(r[0] in ("pocket", "slot") or r[1] not in ("top", "bottom") for r in cuts):
            return None
        return _turned_yaw(scene, draft, code)
    local = local_search._inverse(code, scene.obs, draft.tilt)
    points = surface_fit._cloud(scene.depth, scene.seen & scene.fit, float(scene.obs["pitch_mm"]))
    points = points[np.linspace(0, len(points) - 1, min(len(points), 4500), dtype=int)]
    trial = deepcopy(local)

    def loss(a):
        trial[-2][1] = a
        xyz = surface_fit._local(points, trial, scene.obs["center_mm"], draft.tilt)
        return float(np.log1p((surface_fit._stock(xyz, trial) / 0.4) ** 2).mean())

    angle = minimize_scalar(loss, bounds=(-17, 17), method="bounded").x
    if abs(angle) < 1e-4 and draft.code[-2][0] != "yaw":
        return None
    rows = deepcopy(code)
    rows[-2][1] = float(angle)
    return rows


def _through(scene, draft, i, block):
    """Restart from the observed through silhouette, including both opposing views."""
    rays, _ = precision._entry_rays(scene, draft, i)
    original = block[0]
    pitch = float(scene.obs["pitch_mm"])
    centers = np.array([r[2:4] for r in readable.copies(block)])
    xy = rays[np.isnan(rays[:, 7]), :2]
    if len(xy) < 4:
        return None
    # Crop whole components only after grouping. Cropping individual rays
    # around a bad draft centre clips a crescent from the actual opening.
    neighbours = cKDTree(xy).query_pairs(2.2 * pitch, output_type="ndarray")
    graph = coo_array((np.ones(len(neighbours)), neighbours.T), shape=(len(xy), len(xy)))
    count, labels = connected_components(graph, directed=False)
    blobs = []
    for label in range(count):
        points = xy[labels == label]
        if len(points) < 4:
            continue
        centre = np.median(points, axis=0)
        # Median radius among samples inside a disk is R/sqrt(2).
        diameter = 2 * math.sqrt(2) * np.median(np.linalg.norm(points - centre, axis=1))
        if original[4] * 0.3 <= diameter <= original[4] * 2.5:
            blobs.append((centre, float(diameter)))
    if not blobs:
        return None
    # One component per instance, allowing a restart well outside the old
    # four-millimetre search box. Other cuts never directly alter the code.
    observed, sizes = (np.asarray(column) for column in zip(*blobs, strict=True))
    distances = np.linalg.norm(centers[:, None] - observed[None], axis=2)
    eligible = distances <= original[4] / 2 + 12
    costs = np.where(eligible, distances + 0.25 * abs(sizes - original[4]), 1e6)
    offsets, diameters = [], []
    for inst, b in zip(*linear_sum_assignment(costs), strict=True):
        if not eligible[inst, b]:
            continue
        # Rotate an orbital copy's residual back into its original parameter frame.
        delta = observed[b] - centers[inst]
        if len(block) > 1 and block[1][0] == "circular":
            angle = math.tau * inst / len(centers)
            c, s = math.cos(angle), math.sin(angle)
            delta = np.array([c * delta[0] + s * delta[1], -s * delta[0] + c * delta[1]])
        offsets.append(delta)
        diameters.append(sizes[b])
    if not offsets:
        return None
    offset, diameter = np.median(offsets, axis=0), np.median(diameters)
    start = deepcopy(block)
    start[0][2:5] = [*(np.asarray(original[2:4]) + offset).tolist(), float(max(diameter, 0.1))]
    trial = draft.code.copy()
    trial[i : i + len(block)] = _fit_block(rays, start)
    return trial


def continuous(scene, code):
    base, details = precision.continuous(scene, code)
    return numeric_steps(scene, base, details)


NUMERIC = ("stock_yaw", "through_outline", "through_diameter", "shoulder")


def numeric_steps(scene, base, details, enabled=NUMERIC):
    """Apply individually switchable restarts to the same frozen continuous fit."""
    require(set(enabled) <= set(NUMERIC), "unknown numeric step")
    before = base
    ranking, _ = partitions(scene.fit)
    trials = []

    def consider(name, i, candidate):
        nonlocal base
        if candidate is None or candidate == base.code:
            return
        trial = scene.render(candidate, base.tilt)
        evidence = local_search.compare(scene.depth, scene.seen, base.image, trial.image, ranking)
        take = evidence["margin"] > 0
        trials.append(dict(name=name, index=i, code=candidate, take=take, **evidence))
        if take:
            base = trial

    def attempt(name, i, candidate):
        try:
            consider(name, i, candidate())
        except Exception as exc:
            trials.append(dict(name=name, index=i, failure=type(exc).__name__))

    def rank_rows(name, i, variants):
        nonlocal base
        # A common set of rays gives every candidate the same denominator.
        options = [base]
        seen_rows = {tuple(base.code[i])}
        depth, mask = base.image
        changes = np.zeros_like(scene.seen)
        for segment in variants:
            if tuple(segment) in seen_rows:
                continue
            seen_rows.add(tuple(segment))
            code = base.code.copy()
            code[i] = segment
            try:
                draft = scene.render(code, base.tilt)
            except Exception as exc:
                trials.append(dict(name=name, index=i, failure=type(exc).__name__))
                continue
            other, valid = draft.image
            changes |= (valid != mask) | (valid & mask & (abs(other - depth) > 0.05))
            options.append(draft)
        changes &= ranking
        if not changes.any():
            return

        def loss(draft):
            prediction, visible = (array[changes] for array in draft.image)
            observed = scene.seen[changes]
            depth = scene.depth[changes]
            return float(
                np.where(
                    visible != observed,
                    3.0,
                    np.where(visible, np.minimum(abs(prediction - depth), 3.0), 0),
                ).mean()
            )

        losses = [loss(draft) for draft in options]
        best = int(np.argmin(losses))
        for k, draft in enumerate(options[1:], 1):
            trials.append(
                dict(
                    name=name,
                    index=i,
                    code=draft.code,
                    take=k == best,
                    n=int(changes.sum()),
                    old=losses[0],
                    new=losses[k],
                )
            )
        base = options[best]

    if "stock_yaw" in enabled:
        attempt("stock_yaw", len(base.code) - 2, lambda: _yaw(scene, base))
    for i, block in surface_fit._blocks(base.code):
        if block[0][0] == "through":
            if "through_outline" in enabled:
                attempt("through_outline", i, lambda: _through(scene, base, i, block))
            if "through_diameter" not in enabled:
                continue
            rank_rows(
                "through_diameter",
                i,
                [base.code[i][:4] + [item["code"][i][4]] for item in details["trials"]],
            )
        elif block[0][0] == "countersink" and "shoulder" in enabled:
            # Historical fit-ray minimization can discard a closer shoulder.
            # Compare every available numeric shoulder on independent rays,
            # freezing the rest of the selected draft.
            variants = []
            for item in details["trials"]:
                segment = item["code"][i]
                variants.extend((segment, [*base.code[i][:7], segment[7]]))
            rank_rows("shoulder", i, variants)
    return base, dict(
        before=before.code,
        baseline_trials=details["trials"],
        trials=trials,
        baseline_tilt=before.tilt,
    )


def _records(scene, base, full):
    _, held = partitions(scene.fit)
    pitch = float(scene.obs["pitch_mm"])
    small_ids = {i for i, block in surface_fit._blocks(base.code) if width(block[0]) / pitch < 12}
    small_results = [
        small(scene, base, i, block, held)
        for i, block in surface_fit._blocks(base.code)
        if i in small_ids
    ]
    records = [r for r in small_results if "candidate" in r]
    weak = [dict(kind="small_type", index=r["index"]) for r in small_results if r["weak"]]
    enabled = {"sibling", *(a for a in full if a in ("count", "remove"))}
    for r in local_search.comparisons(
        scene, base, enabled=enabled, held=held, skip_siblings=small_ids
    ):
        i = r["index"]
        if r["action"] == "sibling":
            kind = base.code[i][0]
            r["action"] = action(kind, type_search.SIBLING[kind])
            if (
                r.get("failed")
                or abs(r["fair"]["margin"]) < 0.4
                or (r["fair"]["margin"] > 0.1 and r["gain"] <= 0.1)
            ):
                weak.append(dict(kind="step_type" if kind in STEPS else "bottom_type", index=i))
        records.append(r)
    return records, weak, small_results


def questions(option, enabled):
    require(set(enabled) <= set(QUESTIONS), "unknown question")
    return [*option["mandatory"], *(q for q in option["uncertain"] if q["kind"] in enabled)]


def _refine(code, obs, edits, development, inspect_draft):
    start, reason, repair = local_search.repair(code)
    if start is None:
        return gated_search.failure(code, reason)
    scene = type_search.Scene(obs)
    base, diagnostics = continuous(scene, start)
    records, weak, small_results = _records(scene, base, EDITS if development else edits)
    _, held = partitions(scene.fit)
    cache = {}

    def option(allowed):
        picked = [r for r in records if r["action"] in allowed]
        candidate, _, actions = local_search.decide(base.code, picked, 0.1, 0.4)
        token = repr(candidate)
        if token not in cache:
            draft = base
            conflict = False
            if actions:
                try:
                    draft = scene.render(candidate, base.tilt)
                    win = local_search.compare(
                        scene.depth, scene.seen, base.image, draft.image, held
                    )
                    isolated_small = len(actions) == 1 and any(
                        r.get("action") == actions[0]["action"]
                        and r["index"] == actions[0]["index"]
                        for r in small_results
                    )
                    require(isolated_small or win["margin"] > 0, "combined edits contradict scan")
                except Exception:
                    draft, conflict = base, True
            evidence = inspect_draft(scene, draft) if inspect_draft is not None else {}
            verified = (
                evidence["verifiers"]["fixed"] == "pass"
                if "verifiers" in evidence
                else scene.verify(draft)
            )
            cache[token] = dict(
                code=draft.code,
                verified=verified,
                score=draft.summary(),
                conflict=conflict,
                inspection=evidence,
            )
        result = cache[token]
        hard = []
        conditional = weak + gated_search.tiny(result["code"], float(obs["pitch_mm"]))
        if repair and repair["removed"]:
            hard.append(dict(kind="invalid cut removed", indices=repair["removed"]))
        if result["conflict"]:
            hard.append(dict(kind="conflicting edits"))
            actions = []
        hard.extend(
            dict(kind="cut removed", index=a["index"]) for a in actions if a["action"] == "remove"
        )
        return dict(result, mandatory=hard, uncertain=conditional, actions=actions)

    replay = {
        gated_search.key(k): option(k)
        for k in (gated_search.subsets(EDITS) if development else [(), edits])
    }
    selected = replay[gated_search.key(edits)]
    return selected["code"], dict(
        continuous=base.code,
        continuous_accepted=replay["continuous"]["verified"],
        accepted=selected["verified"],
        continuous_tilt=base.tilt,
        tilt_deg=base.tilt,
        replay=replay,
        actions=selected["actions"],
        comparisons=records,
        small=small_results,
        small_seconds=sum(r["seconds"] for r in small_results),
        diagnostics=diagnostics,
        repaired=repair is not None,
        repair=repair,
    )


def refine(code, obs, *, edits=(), development=False, timeout=180, inspect_draft=None):
    camera.validate_observation(obs)
    require("negative_mask" in obs and tuple(edits) in gated_search.subsets(EDITS), "bad fit input")
    require(not development or not edits, "development collects all alternatives")
    if not code:
        return gated_search.failure(code, "absent")
    try:
        return bounded(timeout, _refine, code, obs, edits, development, inspect_draft)
    except (TimeoutError, RuntimeError) as exc:
        return gated_search.failure(code, type(exc).__name__)
