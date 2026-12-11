"""Development-gated structural edits on learned drafts.

Inference never receives target geometry. Development collects executable,
reverified alternatives for paired replay. Additions exist only in that replay.
"""

from itertools import combinations
import math
from types import SimpleNamespace

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from formacad.data import camera, readable
from formacad.eval.aligned_study import decision
from formacad.kernel import program
from formacad.kernel.axial_program import bounds, require
from formacad.kernel.deadline import bounded
from formacad.solvers import local_search, program_fit, type_search

EDITS = ("sibling", "count", "remove")
QUESTIONS = ("bottom_type", "step_type", "local")
STEPS = ("counterbore", "countersink")
VIEWS = ("right", "back", "top", "left", "front", "bottom")


def subsets(items):
    for n in range(len(items) + 1):
        yield from combinations(items, n)


def key(edits):
    return "+".join(edits) or "continuous"


def windows(actual, seen, image):
    """Mean absolute depth in mm. Both ray colours enter, absent depth never means zero."""
    predicted, mask = image
    valid = seen & mask
    kernel = np.ones((1, 3, 3))
    count = ndimage.convolve(valid.astype(float), kernel, mode="constant")
    error = np.where(valid, abs(actual - predicted), 0).astype(float)
    return ndimage.convolve(error, kernel, mode="constant") / np.maximum(count, 1)


def footprints(scene, draft, scale):
    """Project the actual face plane through fitted tilt, yaw and translation.

    Use the view facing each opening. Expand patterns and the full shape of each
    mouth, including the straight section of slots. Row indices refer to this draft.
    """
    stock, groups, pose = readable.split(draft.code)
    if not groups:
        return
    limits = bounds(
        program._stock(stock[0], stock[1][1] if len(stock) > 1 and stock[1][0] == "draft" else 0)
    )
    yaw = pose[0][1] if pose[0][0] == "yaw" else 0
    rotation = (
        Rotation.from_euler("xyz", draft.tilt, degrees=True)
        * Rotation.from_euler("z", yaw, degrees=True)
    ).as_matrix()
    shift = np.asarray(pose[-1][1:]) - scene.obs["center_mm"]
    n = scene.depth.shape[-1]
    axis_mm = (np.arange(n) - (n - 1) / 2) * float(scene.obs["pitch_mm"])
    index = len(stock)
    for group in groups:
        for copy, row in enumerate(readable.copies(group)):
            view = VIEWS.index(row[1])
            axis = view % 3
            uv = [(axis + 1) % 3, (axis + 2) % 3]
            face = [j for j in range(3) if j != axis]
            origin = shift[uv] + rotation[uv, axis] * limits[int(view < 3), axis]
            inverse = np.linalg.inv(rotation[np.ix_(uv, face)])
            col = axis_mm[None, :] - origin[0]
            line = axis_mm[:, None] - origin[1]
            x = abs(inverse[0, 0] * col + inverse[0, 1] * line - row[2])
            y = abs(inverse[1, 0] * col + inverse[1, 1] * line - row[3])
            a = scale * (row[6] if row[0] in STEPS else row[4]) / 2
            if row[0] == "pocket":
                mask = (x <= a) & (y <= scale * row[5] / 2)
            elif row[0] == "slot":
                b = scale * row[5] / 2
                mask = np.maximum(0, x - a + b) ** 2 + y * y <= b * b
            else:
                mask = x * x + y * y <= a * a
            yield index, copy, view, mask
        index += len(group)


def local_scores(scene, draft):
    if not any(row[0] in program.CUTS for row in draft.code):
        return []
    residual = windows(scene.depth, scene.seen, draft.image)
    return [
        dict(index=i, copy=copy, view=view, mm=float(residual[view][mask].max(initial=0)))
        for i, copy, view, mask in footprints(scene, draft, 1.25)
    ]


class AdditionScreen:
    """Restrict the proposal before ranking, using fitting observations only."""

    def __init__(self, scene, base):
        self.scene, self.base = scene, base
        stock, _, pose = readable.split(base.code)
        depth, self.blank = scene.render(stock + pose, base.tilt).image
        pred, mask = base.image
        self.existing = self.blank & (~mask | (abs(depth - pred) > 0.05))
        for _, _, v, area in footprints(scene, base, 1):
            self.existing[v] |= area
        self.agree = scene.seen & mask & (abs(scene.depth - pred) <= 3 * program_fit.SCREEN_MM)
        # Match the full verifier's one-pixel silhouette allowance. Fit-only
        # extents include both opposing cameras to tolerate one-sided dropout.
        gaps = []
        for axis in range(3):
            seen = (scene.seen[axis] | scene.seen[axis + 3]) & scene.fit
            stock_mask = self.blank[axis] & scene.fit
            if not seen.any() or not stock_mask.any():
                gaps.append(scene.depth.shape[-1])
                continue
            for op in (np.min, np.max):
                gaps.append(
                    abs(op(np.argwhere(seen), axis=0) - op(np.argwhere(stock_mask), axis=0)).max()
                )
        self.gap = int(max(gaps))

    def measure(self, view, region):
        # Fill the checkerboard, then inspect an unbroken outer collar of
        # fitting pixels. Allow no image-edge truncation or contact with cuts.
        footprint = ndimage.binary_fill_holes(
            ndimage.binary_closing(region, np.ones((3, 3))) | region
        )
        collar = ndimage.binary_dilation(footprint, np.ones((5, 5))) & ~footprint & self.scene.fit
        touching = ndimage.binary_dilation(footprint, np.ones((3, 3)))
        edge = bool(touching[[0, -1]].any() or touching[:, [0, -1]].any())
        overlap = bool(np.any(footprint & self.existing[view]))
        touches = bool(np.any(touching & self.existing[view]))
        stock = self.blank[view]
        distance = ndimage.distance_transform_edt(stock) - ndimage.distance_transform_edt(~stock)
        clearance = float(distance[footprint].min()) if footprint.any() else 0
        enclosed = bool(collar.any() and self.agree[view][collar].all())
        inside = bool(not edge and footprint.any() and stock[touching].all())
        return dict(
            face=VIEWS[view],
            clearance_px=clearance,
            clearance_mm=clearance * float(self.scene.obs["pitch_mm"]),
            overlap=overlap,
            touches=touches,
            enclosed=enclosed,
            inside=inside,
            stock_gap_px=self.gap,
            eligible=inside and enclosed and not touches and self.gap <= 1,
        )

    def eligible(self, view, region):
        return self.measure(view, region)["eligible"]


def tiny(code, pitch):
    return [
        dict(kind="tiny_step", index=i)
        for i, row in enumerate(code)
        if row[0] in STEPS and row[6] < 8 * pitch
    ]


def questions(option, policy, local=None):
    enabled = set(policy["questions"])
    out = list(option["mandatory"])
    out.extend(q for q in option["uncertain"] if q["kind"] in enabled)
    use_local = "local" in enabled if local is None else local
    if use_local:
        out.extend(
            dict(kind="local", **r) for r in option["local"] if r["mm"] > policy["threshold_mm"]
        )
    return out


def route(option, policy, local=None):
    return decision(option["verified"], questions(option, policy, local))


def validate(policy):
    require(
        set(policy) == {"edits", "questions", "threshold_mm"}
        and tuple(policy["edits"]) in subsets(EDITS)
        and tuple(policy["questions"]) in subsets(QUESTIONS)
        and math.isfinite(policy["threshold_mm"])
        and policy["threshold_mm"] >= 0,
        "invalid frozen policy",
    )


def apply(info, policy):
    """Replay two already checked drafts. Never infer acceptance from the parent."""
    validate(policy)
    replay = info["replay"]
    base, final = replay["continuous"], replay[key(policy["edits"])]
    info.update(
        continuous=base["code"],
        continuous_score=base["score"],
        continuous_accepted=base["verified"],
        continuous_unresolved=questions(base, policy),
        accepted=final["verified"],
        final=final["score"],
        unresolved=questions(final, policy),
        actions=final["actions"],
        changed_type=bool(final["actions"]),
    )
    for prefix, option in (("continuous_", base), ("", final)):
        info[prefix + "local_scores"] = option["local"]
        info[prefix + "without_local"] = route(option, policy, False)
        info[prefix + "with_local"] = route(option, policy, True)
    return final["code"], info


def _refine(code, obs, policy, development):
    from formacad.solvers import precision

    start, reason, repair = local_search.repair(code)
    if start is None:
        return failure(code, reason)
    scene = type_search.Scene(obs)
    base, info = precision.continuous(scene, start)
    # The sibling comparison also drives questions when automatic flips are off.
    enabled = EDITS if development else (*policy["edits"], "sibling")
    records = list(local_search.comparisons(scene, base, enabled=enabled))
    pitch = float(obs["pitch_mm"])
    mandatory = tiny(base.code, pitch)
    if repair and repair["removed"]:
        mandatory.append(dict(kind="invalid cut removed", indices=repair["removed"]))
    _, weak, _ = local_search.decide(base.code, records, 0.1, 0.4)
    weak = [
        dict(q, source=q["kind"], kind="step_type" if q["kind"] in STEPS else "bottom_type")
        for q in weak
    ]
    cache = {}

    def evaluate(changes):
        candidate, _, actions = local_search.decide(base.code, changes, 0.1, 0.4)
        opaque = repr(candidate)
        if opaque not in cache:
            draft = base
            conflict = False
            if actions:
                try:
                    draft = scene.render(candidate, base.tilt)
                    win = local_search.compare(
                        scene.depth, scene.seen, base.image, draft.image, ~scene.fit
                    )
                    require(win["margin"] > 0, "combined edits contradict scan")
                except Exception:
                    draft = base
                    conflict = True
            verified = scene.verify(draft)
            cache[opaque] = dict(
                code=draft.code,
                verified=verified,
                score=draft.summary(),
                conflict=conflict,
                local=local_scores(scene, draft),
            )
        result = cache[opaque]
        hard = list(mandatory)
        for q in tiny(result["code"], pitch):
            if q not in hard:
                hard.append(q)
        if result["conflict"]:
            hard.append(dict(kind="conflicting edits"))
            actions = []
        hard.extend(
            dict(kind="cut removed", index=a["index"]) for a in actions if a["action"] == "remove"
        )
        return dict(result, actions=actions, mandatory=hard, uncertain=weak)

    replay = {}
    for edits in subsets(EDITS) if development else [(), tuple(policy["edits"])]:
        replay[key(edits)] = evaluate([r for r in records if r["action"] in edits])
    research = {}
    if development:
        # A stock with independently invalid rims can become valid after a cut.
        # Missing outline evidence vetoes both research arms for this comparison,
        # without discarding the executable baseline or the production edits.
        try:
            screen = AdditionScreen(scene, base)
        except Exception as exc:
            research["screen_failure"] = local_search.cause(exc)
            screen = None
        for restricted, name in [(False, "add"), (True, "restricted")]:
            if screen is None:
                replay[name] = replay["continuous"]
                continue
            candidate = local_search.addition(
                scene, base, eligible=screen.eligible if restricted else None
            )
            option = replay["continuous"]
            if candidate:
                candidate["end"] = candidate["index"]
                trial = evaluate([candidate])
                if trial["actions"]:
                    proposed = SimpleNamespace(code=trial["code"], tilt=base.tilt)
                    _, _, view, area = list(footprints(scene, proposed, 1))[-1]
                    landing = screen.measure(view, area)
                    landing["kind"] = trial["code"][candidate["index"]][0]
                    research[name] = landing
                    if not restricted or landing["eligible"]:
                        option = trial
            replay[name] = option
    info.update(
        replay=replay,
        addition=research,
        comparisons=records,
        tried=len(records),
        repaired=repair is not None,
        repair=repair,
        raw_failure=reason,
        continuous_tilt=base.tilt,
        tilt_deg=base.tilt,
        fit_accepted=base.code != start,
    )
    return apply(info, policy)


def failure(code, reason):
    _, info = local_search.failure(code, reason)
    for prefix in ("", "continuous_"):
        info[prefix + "without_local"] = info[prefix + "with_local"] = "refuse"
    info["continuous_unresolved"] = []
    return code, info


def refine(code, obs, *, policy=None, development=False, timeout=180):
    """Pass already decoded raw code. Development returns the unchanged fit plus replay."""
    camera.validate_observation(obs)
    require("negative_mask" in obs, "six views required")
    if development:
        require(policy is None, "calibration collects every predeclared option")
        policy = dict(edits=[], questions=[], threshold_mm=0.0)
    require(policy is not None, "frozen policy required")
    validate(policy)
    if not code:
        return failure(code, "absent")
    try:
        return bounded(timeout, _refine, code, obs, policy, development)
    except (TimeoutError, RuntimeError) as exc:
        return failure(code, type(exc).__name__)
