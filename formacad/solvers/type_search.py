"""One-edit structural search on six noisy orthographic views.

Propose and rank edits using fitting rays only. Rebuild in OCCT. Admit a
structural edit only if the untouched checkerboard beats the raw, pose-only
and continuous alternatives on worst error and does no worse on mean error.
The final all-ray check authorizes human inspection only.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from formacad.data import camera, readable
from formacad.kernel import program
from formacad.kernel.axial_program import require
from formacad.kernel.deadline import bounded
from formacad.solvers import program_fit, surface_fit

SIBLING = dict(
    blind="point",
    point="blind",
    counterbore="countersink",
    countersink="counterbore",
    fillet="chamfer",
    chamfer="fillet",
)


def merged_start(code):
    """Fixed representatives discard both binary type decisions, retaining the numbers."""
    names = dict(point="blind", countersink="counterbore")
    return [[names.get(row[0], row[0]), *row[1:]] for row in code]


def variants(code):
    """All legal one-edit neighbours, including the count-two to singleton transition."""
    stock, groups, pose = readable.split(code)
    rims = {r[1]: r for r in stock if r[0] in program.EDGES}
    plain = [r for r in stock if r[0] not in program.EDGES]

    def assemble(edges, blocks):
        return [
            r.copy()
            for r in [
                *plain,
                *(edges[k] for k in ("top", "bottom") if k in edges),
                *readable._flatten(blocks),
                *pose,
            ]
        ]

    for face in ("top", "bottom"):
        old = rims.get(face)
        for kind in (*program.EDGES, None):
            if kind == (old[0] if old else None):
                continue
            edges = rims.copy()
            if kind:
                edges[face] = [kind, face, old[2] if old else 2.0]
            else:
                del edges[face]
            yield "rim", assemble(edges, groups)
    for i, block in enumerate(groups):

        def replace(rows):
            return assemble(rims, groups[:i] + [rows] + groups[i + 1 :])

        row = block[0]
        if row[0] in SIBLING:
            yield "sibling", replace([[SIBLING[row[0]], *row[1:]], *block[1:]])
        if len(block) == 2:
            op, count, *rest = block[1]
            for new in (count - 1, count + 1):
                if new <= 32:
                    yield "count", replace([row, [op, new, *rest]] if new > 1 else [row])
        yield "remove", replace([])


def better(trial, control, *, continuous=False):
    """Only numeric edits can break a tie at an unchanged worst window.

    Even there both original global bounds must hold. The worst window among
    those whose score changed must improve strictly. Identical images fail.
    """
    if trial.mean() > control.mean() or trial.max() > control.max():
        return False
    if trial.max() < control.max():
        return True
    if not continuous:
        return False
    changed = trial != control
    return bool(changed.any() and trial[changed].max() < control[changed].max())


@dataclass
class Draft:
    code: list
    tilt: list
    centered: np.ndarray
    image: tuple
    held: np.ndarray
    cost: float

    def summary(self):
        return dict(worst=float(self.held.max()), mean=float(self.held.mean()), fit=self.cost)


class Scene:
    def __init__(self, obs):
        self.obs = obs
        self.depth, self.seen = program_fit.observed(obs)
        self.fit = program_fit._partition(self.seen.shape[-1])

    def render(self, code, tilt, tri=None):
        # Code is already in scan coordinates. Only residual tilt about its
        # own stock origin is a nuisance. Pose-only leaves CAD numbers intact.
        if tri is None:
            tri = program.triangles(code)
        move = np.asarray(code[-1][1:])
        rot = Rotation.from_euler("xyz", tilt, degrees=True).as_matrix()
        centered = (tri - move) @ rot.T + move - self.obs["center_mm"]
        image = program_fit._render(centered, self.obs)
        held = program_fit._held_windows(self.depth, self.seen, image, ~self.fit)
        worst, mean = program_fit._held_error(self.depth, self.seen, image, self.fit)
        return Draft(code, tilt, centered, image, held, mean + 0.01 * worst)

    def verify(self, draft):
        try:
            program_fit._verify(draft.centered, self.obs, draft.image, self.depth, self.seen)
            return True
        except Exception:
            return False

    def fit_numbers(self, code, initial, tilt):
        rows, angles = surface_fit.exterior(
            code, initial, tilt, self.obs, self.depth, self.seen, self.fit, scan_frame=True
        )
        rows = surface_fit.cuts(
            rows, angles, self.obs, self.depth, self.seen, self.fit, program_fit.images
        )
        center = self.obs["center_mm"]
        rot = Rotation.from_euler("xyz", angles, degrees=True)
        start = np.asarray(code[-1][1:])
        move = center + rot.apply(np.asarray(rows[-1][1:]) - center)
        rows[-1][1:] = np.clip(move, start - 4, start + 4).tolist()
        # A stock or placement that already matches the scan can be degraded
        # by fitting noisy silhouette points. Retain the paired cut-only trial
        # even when the edited stock would make the full candidate unbuildable.
        local = [
            new if new[0] in (*program.CUTS, *program.PATTERNS) else old
            for old, new in zip(code, rows, strict=True)
        ]
        choices = []
        for trial in [rows, local] if local != rows else [rows]:
            try:
                choices.append(self.render(trial, angles))
            except Exception:
                continue
        require(choices, "no executable numeric proposal")
        return min(choices, key=lambda draft: draft.cost)


def _search(code, obs, discrete):
    scene = Scene(obs)
    original = program.triangles(code)
    raw = scene.render(code, [0.0] * 3, original)
    selected = proposal = raw
    info = dict(
        initial=raw.summary(),
        tried=0,
        failed_candidates=0,
        changed_type=False,
        tie_adopted=False,
        fit_error=False,
    )
    try:
        points = program_fit._points(scene.depth, scene.seen, scene.fit, float(obs["pitch_mm"]))
        initial, tilt = program_fit._align(code, original, obs, points, 6)
        proposal = scene.fit_numbers(code, initial, tilt)
        aligned = scene.render(code, proposal.tilt, original)
        info.update(trial=proposal.summary(), pose_only=aligned.summary())
        if better(aligned.held, raw.held, continuous=True):
            selected = aligned
        if all(better(proposal.held, ref.held, continuous=True) for ref in (raw, aligned)):
            selected = proposal
            info["tie_adopted"] = any(not better(proposal.held, ref.held) for ref in (raw, aligned))
    except Exception:
        info["fit_error"] = True

    continuous = selected
    accepted = scene.verify(continuous)
    info.update(
        continuous=continuous.code,
        continuous_accepted=accepted,
        continuous_score=continuous.summary(),
        continuous_tilt=continuous.tilt,
    )
    if discrete:
        # A single proposal, chosen before consulting held results. Even a
        # rejected numeric fit can seed search. Never train a second candidate
        # on the outcome of a held comparison.
        winner = None
        for action, candidate in variants(proposal.code):
            info["tried"] += 1
            try:
                draft = scene.fit_numbers(candidate, candidate, proposal.tilt[:2])
                if winner is None or draft.cost < winner.cost:
                    winner, choice = draft, action
            except Exception:
                info["failed_candidates"] += 1
        if winner is not None:
            aligned = scene.render(code, winner.tilt, original)
            info.update(
                search_trial=winner.summary(),
                search_pose_only=aligned.summary(),
                proposed_action=choice,
            )
            if all(better(winner.held, ref.held) for ref in (raw, aligned, continuous)):
                selected = winner
                info["changed_type"] = True
                accepted = scene.verify(selected)

    info.update(
        final=selected.summary(),
        tilt_deg=selected.tilt,
        accepted=accepted,
        fit_accepted=selected.code != code,
    )
    return selected.code, info


def refine(code, obs, *, merged=False, timeout=180, discrete=True):
    """Run in an isolated CPU worker. Refuse on failure or deadline."""
    camera.validate_observation(obs)
    require("negative_mask" in obs, "six views required")
    if merged:
        code = merged_start(code)
    try:
        return bounded(timeout, _search, code, obs, discrete)
    except (TimeoutError, RuntimeError) as exc:
        return code, dict(
            accepted=False,
            fit_accepted=False,
            fit_error=True,
            failure=type(exc).__name__,
            continuous=code,
            continuous_accepted=False,
            tried=0,
            changed_type=False,
        )
