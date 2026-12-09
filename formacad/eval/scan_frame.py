"""Scan-frame supervision and bounded, evaluation-only surface registration."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from formacad.data import camera, readable
from formacad.eval import programs as study
from formacad.kernel import program
from formacad.kernel.axial_program import require


def _center(tri):
    return (tri.min((0, 1)) + tri.max((0, 1))) / 2


def pose(tri, seed, *, legacy=False):
    """Return world transform R,t. Legacy reproduces the original origin pivot."""
    rng = readable._rng(0, seed)

    def axis():
        vector = rng.standard_normal(3)
        return vector / np.linalg.norm(vector)

    matrix = Rotation.from_rotvec(axis() * math.radians(rng.uniform(0, 2))).as_matrix()
    shift = axis() * rng.uniform(0, 1)
    if not legacy:
        center = _center(np.asarray(tri))
        shift += center - matrix @ center
    return matrix, shift


def canonical(code):
    """Keep yaw when a turned tool cannot rotate within its own instruction."""
    if (
        code[0][0] in ("cylinder", "revolve")
        and code[-2][0] == "yaw"
        and any(
            row[0] in program.CUTS
            and (row[0] in ("slot", "pocket") or row[1] not in ("top", "bottom"))
            for row in code
        )
    ):
        rows = program.canonical(code[:-2] + code[-1:])
        rows.insert(-1, code[-2].copy())
        return program.validate(rows)
    return program.canonical(code)


def label(code, matrix, shift):
    """Project the observed pose into the grammar, leaving residual tilt unlabelled."""
    if code is None:
        return None
    _, _, z, w = Rotation.from_matrix(matrix).as_quat()
    angle = math.degrees(2 * math.atan2(z, w)) % 360
    if angle > 180:
        angle -= 360
    rows = [r.copy() for r in code[:-1]]
    if rows[-1][0] == "yaw":
        angle += rows.pop()[1]
    if angle:
        rows.append(["yaw", angle])
    rows.append(["move", *(matrix @ code[-1][1:] + shift).tolist()])
    return canonical(rows)


def capture(code, tri, seed):
    matrix, shift = pose(tri, seed)
    scanned = tri @ matrix.T + shift
    span = np.ptp(scanned, axis=(0, 1))
    frame = dict(
        center_mm=5 * np.round(_center(scanned) / 5),
        pitch_mm=5 * np.ceil((max(span) + 8) / 5) / 126,
    )
    return label(code, matrix, shift), scanned, camera.render(scanned, frame)


def _for_matching(code):
    rows = canonical(code)
    # Yaw is a continuous coordinate. Omission encodes exactly zero.
    if rows[-2][0] != "yaw":
        rows.insert(-1, ["yaw", 0.0])
    return rows


def errors(truth, code):
    return study.errors(_for_matching(truth), _for_matching(code))


def close(diff):
    return study.close(diff) and math.hypot(*(diff["move." + k][0] for k in "xyz")) <= 1


def _sample(tri):
    """Uniform area sampling with a fixed common random stream for repeatability."""
    rng = np.random.default_rng(5800)
    a, b, c = np.moveaxis(tri, 1, 0)
    normal = np.cross(b - a, c - a)
    weight = np.linalg.norm(normal, axis=1)
    ids = rng.choice(len(a), 20000, p=weight / weight.sum())
    u, v = rng.random((2, 20000, 1))
    root = np.sqrt(u)
    points = (1 - root) * a[ids] + root * ((1 - v) * b[ids] + v * c[ids])
    return points, normal[ids] / weight[ids, None]


def _cap(vector, maximum):
    return vector * (maximum / max(maximum, np.linalg.norm(vector)))


def register(target, draft):
    """Point-to-plane ICP, projecting the cumulative motion about the draft centre.

    Start with bounded box-centre translation. Robust weights limit the influence
    of missing features. No score, labels or scan rays guide the registration.
    """
    target = np.asarray(target, float)
    draft = np.asarray(draft, float)
    require(np.isfinite(target).all() and np.isfinite(draft).all(), "non-finite mesh")
    center = _center(draft)
    ref, normals = _sample(target)
    moving, _ = _sample(draft)
    moving -= center
    tree = cKDTree(ref)
    rotation = np.eye(3)
    displacement = _cap(_center(target) - center, 3)
    for _ in range(10):
        rotated = moving @ rotation.T
        xyz = rotated + (center + displacement)
        _, ids = tree.query(xyz)
        axes = normals[ids]
        offset = np.einsum("ij,ij->i", ref[ids] - xyz, axes)
        jac = np.column_stack((np.cross(rotated, axes), axes))
        weights = 1 / np.hypot(1, offset)
        step = np.linalg.lstsq(jac * weights[:, None], offset * weights, rcond=None)[0]
        update = Rotation.from_rotvec(step[:3]) * Rotation.from_matrix(rotation)
        rotation = Rotation.from_rotvec(_cap(update.as_rotvec(), math.radians(2.5))).as_matrix()
        displacement = _cap(displacement + step[3:], 3)
        if np.linalg.norm(step) < 1e-8:
            break
    return rotation, center - rotation @ center + displacement


def blocks(target, candidate):
    """Pass if no all-bad stride-one square exists in any view, for sides two and three."""
    for k in ("center_mm", "pitch_mm"):
        require(np.array_equal(target[k], candidate[k]), "different scoring frames")
    result = np.ones(2, bool)
    for prefix in camera.VIEWS:
        a, b = (v[prefix + "mask"] for v in (target, candidate))
        require(a.shape == b.shape == (3, 128, 128), "expected native six-view scoring")
        delta = np.abs(
            np.asarray(target[prefix + "depth_mm"], float) - candidate[prefix + "depth_mm"]
        )
        require(np.isfinite(delta).all(), "non-finite depth")
        bad = (a != b) | (a & b & (delta > 1))
        for i in range(2):
            bad = bad[:, :-1, :-1] & bad[:, :-1, 1:] & bad[:, 1:, :-1] & bad[:, 1:, 1:]
            result[i] &= not bad.any()
    return tuple(map(int, result))


def geometry(target, draft):
    matrix, shift = register(target, draft)
    moved = draft @ matrix.T + shift
    center = _center(target)
    pitch = (max(np.ptp(target, axis=(0, 1))) + 8) / 126
    if np.max(abs(moved - center)) > 64 * pitch:
        return (0, 0)  # Do not silently crop an oversized draft.
    frame = dict(center_mm=center, pitch_mm=pitch)
    return blocks(camera.render(target, frame), camera.render(moved, frame))


def grade(truth, code, target_tri):
    """Supply the projected scan label and full tilted truth mesh. Isolate native calls."""
    result = dict(executable=0, exact=0, complete=0, geometry=0, geometry3=0)
    if code is None:
        return result
    try:
        shape = program.build(code)
        result["executable"] = 1
    except Exception as exc:
        return dict(result, failure=type(exc).__name__)
    if truth is not None:
        try:
            diff = errors(truth, code)
            result["exact"] = int(diff is not None)
            if close(diff):
                with TemporaryDirectory() as tmp:
                    program.reopen(shape, Path(tmp) / "check.step")
                result["complete"] = 1
        except Exception as exc:
            result["typed_failure"] = type(exc).__name__
    try:
        result["geometry"], result["geometry3"] = geometry(target_tri, program.tessellate(shape))
    except Exception as exc:
        result["geometry_failure"] = type(exc).__name__
    return result
