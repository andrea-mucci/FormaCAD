"""Readable ordered CAD programs and paired clean cameras for fresh sensor draws."""

from collections import Counter
import json
import math
from pathlib import Path
import random

import numpy as np
from scipy.spatial.transform import Rotation
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut

from formacad.data import programs
from formacad.data.camera import CAMERA_FIELDS, render
from formacad.kernel import program
from formacad.kernel.axial_program import require, bounds
from formacad.kernel.program import canonical

SHARD = 64
AXIS = {
    "top": (2, 1),
    "bottom": (2, -1),
    "right": (0, 1),
    "left": (0, -1),
    "front": (1, -1),
    "back": (1, 1),
}


def split(code):
    stock, groups, pose = [], [], []
    for row in code:
        if row[0] in program.CUTS:
            groups.append([row])
        elif row[0] in program.PATTERNS:
            groups[-1].append(row)
        elif row[0] in ("yaw", "move"):
            pose.append(row)
        else:
            stock.append(row)
    return stock, groups, pose


def copies(group):
    return program._copies(*group) if len(group) > 1 else iter(group)


def _core(stock, slab):
    """Conservative inscribed region for a 1.5 mm floor, including edge treatments.

    Use the smallest tapered section, polygon incircle and maximum rim setback
    throughout. For a turned part use the narrow tier whenever the slab reaches it.
    """
    row = stock[0]
    kind = row[0]
    width, height = (
        (row[2], row[3]) if kind == "polygon" else (row[1], row[3] if kind == "box" else row[2])
    )
    if slab[2][0] < -height / 2 or slab[2][1] > height / 2:
        return False
    setback = max((2 * op[2] for op in stock if op[0] in program.EDGES), default=0.0)
    setback += sum(height * math.tan(math.radians(op[1])) for op in stock if op[0] == "draft")
    x, y = [max(abs(lo), abs(hi)) + setback for lo, hi in slab[:2]]
    if kind == "box":
        return x < width / 2 and y < row[2] / 2
    if kind == "polygon":
        width *= math.cos(math.pi / row[1])
    if kind == "revolve" and slab[2][1] >= row[4] - height / 2:
        width = row[3]
    return math.hypot(x, y) < width / 2


def _envelope(stock, limits, cut):
    kind, face, x, y, width, *args = cut
    axis, sign = AXIS[face]
    if kind in ("pocket", "slot"):
        length, depth = args
    else:
        depth = args[0] if args else 0
        if kind in ("counterbore", "countersink"):
            width = args[1]
        length = width
    box = [(x - width / 2, x + width / 2), (y - length / 2, y + length / 2)]
    start = limits[int(sign > 0), axis]
    end = limits[int(sign < 0), axis]
    floors = [depth] if depth else []
    if kind in ("counterbore", "countersink"):
        # Protect the shoulder even if the narrower pilot is open-ended.
        floors.append(args[2])
    if depth:
        end = start - sign * (depth + 1.5)
    for distance in floors:
        bottom = start - sign * distance
        slab = box.copy()
        slab.insert(axis, sorted((bottom, bottom - sign * 1.5)))
        require(_core(stock, slab), "insufficient blind floor")
    box.insert(axis, sorted((start, end)))
    return box


def separated(stock, limits, group, occupied):
    """Stronger than the 90% requirement: disjoint swept boxes certify 100%.

    Include each blind floor in the exclusion zone. Keep pattern instances
    disjoint too. This rejects some feasible near neighbours by construction.
    """
    boxes = occupied.copy()
    for cut in copies(group):
        box = _envelope(stock, limits, cut)
        for other in boxes:
            require(any(a > d or b < c for (a, b), (c, d) in zip(box, other)), "overlap")
        boxes.append(box)
    return boxes


def _place(stock, groups, limits, rng, stats):
    occupied = []
    placed = []
    for group in groups:
        row = group[0]
        axis, _ = AXIS[row[1]]
        spans = (limits[1] - limits[0]).tolist()
        spans.append(spans.pop(axis))
        for attempt in range(45):
            candidate = group
            if attempt:
                repeat = group[1][:2] if len(group) > 1 else None
                tool = programs._cut(rng, row[0], row[1], spans, repeat)
                candidate = [tool, repeat] if repeat else [tool]
            try:
                occupied = separated(stock, limits, candidate, occupied)
                placed.append(candidate)
                break
            except ValueError as exc:
                stats["placement " + str(exc)] += 1
                continue
        else:
            raise ValueError("no separated placement")
    return placed


def _subtract(shape, limits, group):
    start = volume = shape.Volume()
    for cut in copies(group):
        for tool in program._tools(cut, limits):
            shape = shape._bool_op((shape,), (tool,), BRepAlgoAPI_Cut(), parallel=False)
            new = shape.Volume()
            require(new < volume - 1e-10 * min(1, volume), "ineffective tool")
            volume = new
    return shape, start - volume


def _base(stock):
    raw = program._stock(stock[0], stock[1][1] if len(stock) > 1 and stock[1][0] == "draft" else 0)
    limits = bounds(raw)
    for row in stock:
        if row[0] in program.EDGES:
            edges = program.cq.Workplane(obj=raw).edges(">Z" if row[1] == "top" else "<Z")
            raw = getattr(edges, row[0])(row[2]).val()
    return raw, limits


def _world(shape, pose):
    if len(pose) == 2:
        shape = shape.rotate((0, 0, 0), (0, 0, 1), pose[0][1])
    return shape.translate(tuple(pose[-1][1:]))


def _sequence(shape, limits, groups, pose):
    # OCCT Boolean operations may update tolerances on input faces. A stock
    # rejected by an isolated rebuild can appear valid if tested only after
    # its first cut. Validate the transformed copy before the next Boolean.
    def snapshot(s):
        return program.tessellate(program._valid(_world(s, pose)))

    meshes = [snapshot(shape)]
    measured = []
    for group in groups:
        shape, volume = _subtract(shape, limits, group)
        measured.append((volume, group))
        meshes.append(snapshot(shape))
    return meshes, measured


def _candidate(index, held, attempt, stats):
    code = canonical(programs.compose(index, held, attempt))
    stock, groups, pose = split(code)
    shape, limits = _base(stock)
    groups = _place(
        stock, groups, limits, random.Random(f"readable:{held}:{index}:{attempt}"), stats
    )
    meshes, measured = _sequence(shape, limits, groups, pose)
    ordered = sorted(measured, key=lambda item: -item[0])
    groups = [group for _, group in ordered]
    code = program.validate(stock + _flatten(groups) + pose)
    require(
        programs.holdouts(code) == ((programs.HOLDOUTS[index % 5],) if held else ()), "wrong split"
    )
    if ordered != measured:
        meshes, measured = _sequence(*_base(stock), groups, pose)
        require(all(a[0] >= b[0] - 1e-6 for a, b in zip(measured, measured[1:])), "unstable order")
    return code, meshes


def _sample(index, held=False, stats=None):
    if stats is None:
        stats = Counter()
    for attempt in range(512):
        try:
            code, meshes = _candidate(index, held, attempt, stats)
            return code, meshes, attempt
        except Exception as exc:
            reason = {
                "rotated tool not representable without yaw": "unrepresentable yaw",
                "no separated placement": "no separated placement",
                "expected one valid solid": "invalid stock, prefix or final solid",
                "ineffective tool": "ineffective tool",
                "unstable order": "unstable order",
            }.get(str(exc), "other geometry failure")
            stats["design " + reason] += 1
            if attempt == 511:
                raise


def sample(index, held=False):
    code, meshes, _ = _sample(index, held)
    return code, meshes[-1]


def _rng(domain, seed):
    return np.random.default_rng([5700 + domain, *np.atleast_1d(seed).tolist()])


def clean(triangles, seed):
    rng = _rng(0, seed)

    def axis():
        vector = rng.standard_normal(3)
        return vector / np.linalg.norm(vector)

    matrix = Rotation.from_rotvec(axis() * math.radians(rng.uniform(0, 2))).as_matrix()
    tri = np.asarray(triangles) @ matrix.T + axis() * rng.uniform(0, 1)
    lo, hi = tri.min((0, 1)), tri.max((0, 1))
    frame = dict(
        center_mm=5 * np.round((lo + hi) / 10), pitch_mm=5 * np.ceil((max(hi - lo) + 8) / 5) / 126
    )
    return render(tri, frame)


def noisy(obs, seed, noise=None):
    rng = _rng(1, seed)
    sigma = rng.uniform(0.05, 0.5) if noise is None else noise
    require(0.05 <= sigma <= 0.5, "invalid noise")
    rate = rng.uniform(0.02, 0.15)
    out = {key: np.array(obs[key], copy=True) for key in CAMERA_FIELDS}
    for prefix in ("", "negative_"):
        depth, mask = out[prefix + "depth_mm"], out[prefix + "mask"]
        programs._drop(mask, rate, rng)
        depth[mask] += rng.normal(0, sigma, mask.sum())
        depth[~mask] = 0
    return out


def present(poses, seed, return_index=False):
    index = int(_rng(2, seed).integers(2))
    obs = noisy(poses[index], seed)
    return (obs, index) if return_index else obs


def _path(directory, start):
    return Path(directory) / f"shard-{start:06d}.npz"


def load(directory, start):
    with np.load(_path(directory, start), allow_pickle=False) as data:
        codes = [json.loads(s) for s in data["program"]]
        values = {k: data[k] for k in CAMERA_FIELDS}
    return [
        (code, [{k: v[i, j] for k, v in values.items()} for j in range(2)])
        for i, code in enumerate(codes)
    ]


def _flatten(groups):
    return [row for group in groups for row in group]


def _jitter(code, rng):
    output = []
    for row in code:
        updated = row.copy()
        for i, key in enumerate(program.SPEC[row[0]], 1):
            # Leave placement, angles, counts, face, and through-pilot sentinels fixed.
            if (
                row[0] in ("move", "yaw", "draft")
                or key in ("count", "face")
                or (key == "depth" and row[i] == 0)
            ):
                continue
            updated[i] += rng.uniform(-2, 2)
        output.append(updated)
    return program.validate(output)


def _perturb(stock, groups, pose, rng):
    """One deterministic off-path state per design, resampled only on build failure.

    Missing cuts re-enter the queue in truth volume order. An unwanted cut cannot
    be undone by this add-only decoder; continue with the largest outstanding cut.
    """
    for attempt in range(32):
        try:
            kind = rng.choice(["jitter", "extra"] + (["missing"] if groups else []))
            n = rng.randint(int(kind == "missing"), len(groups))
            included = groups[:n]
            remaining = groups[n:]
            if kind == "missing":
                remaining = [included.pop(rng.randrange(n)), *remaining]
            elif kind == "extra":
                extra = [
                    [
                        "blind",
                        "top",
                        rng.uniform(-18, 18),
                        rng.uniform(-18, 18),
                        rng.uniform(4, 10),
                        rng.uniform(2, 8),
                    ]
                ]
                included.append(extra)
            code = stock + _flatten(included) + pose
            if kind == "extra" and programs.holdouts(code):
                continue
            if kind == "jitter":
                code = _jitter(code, rng)
            return kind, code, remaining[0] if remaining else [], program.triangles(code)
        except Exception:
            continue
    # Unusual numerical failures in off-path solids must not drop a design.
    # Retry a stock-only size perturbation, converging towards known-good stock.
    for step in range(40):
        candidate = [stock[0].copy(), *stock[1:], *pose]
        position = program.SPEC[stock[0][0]].index("width") + 1
        candidate[0][position] += 2.0 ** (-step)
        try:
            return "jitter", candidate, groups[0] if groups else [], program.triangles(candidate)
        except Exception:
            continue
    raise ValueError("failed to construct perturbed prefix")


def prefixes(code, index, meshes):
    """Reuse the checked clean kernel prefixes. Add one off-path state."""
    stock, groups, pose = split(code)
    require(len(meshes) == len(groups) + 1, "incomplete prefix cache")
    for n in range(len(groups) + 1):
        tri = meshes[n]
        yield (
            "clean",
            stock + _flatten(groups[:n]) + pose,
            groups[n] if n < len(groups) else [],
            tri,
        )
    yield _perturb(stock, groups, pose, random.Random(f"prefix:{index}"))


def prefix_arrays(directory, start):
    """Store kernel tessellations, never approximations inferred from target masks.

    Keep only camera frames. Each presentation rasterizes just its requested
    state and pose. This avoids decompressing images for unselected states.
    """
    with np.load(_path(directory, start), allow_pickle=False) as data:
        codes = [json.loads(s) for s in data["program"]]
        values = {k: data[k] for k in ("center_mm", "pitch_mm")}
        sizes = [json.loads(s) for s in data["sizes"]]
        clean_meshes = data["clean_triangles"]
    offset = 0
    labels = []
    meshes = []
    for i, code in enumerate(codes):
        states = []
        cached = []
        for n in sizes[i]:
            require(n > 0 and offset + n <= len(clean_meshes), "invalid prefix cache")
            cached.append(clean_meshes[offset : offset + n])
            offset += n
        for kind, prefix, target, tri in prefixes(code, start + i, cached):
            states.append([kind, prefix, target, len(tri)])
            meshes.append(tri)
        labels.append(json.dumps(states, allow_nan=False))
    require(offset == len(clean_meshes), "extra prefix cache rows")
    return dict(**values, states=labels, triangles=np.concatenate(meshes))


def load_prefix(directory, start):
    """Return lists of (perturbed, next rows or STOP=[], lazy pair of rendered views)."""
    from functools import partial

    with np.load(_path(directory, start), allow_pickle=False) as data:
        centers, pitches = data["center_mm"], data["pitch_mm"]
        labels = [json.loads(s) for s in data["states"]]
        meshes = data["triangles"]
    output = []
    offset = 0
    for i, states in enumerate(labels):
        frames = [dict(center_mm=centers[i, j], pitch_mm=pitches[i, j]) for j in range(2)]
        choices = []
        for kind, _, target, size in states:
            mesh = meshes[offset : offset + size]
            require(len(mesh) == size > 0, "truncated prefix mesh")
            offset += size
            choices.append(
                (kind != "clean", target, [partial(render, mesh, frame) for frame in frames])
            )
        output.append(choices)
    require(offset == len(meshes), "extra prefix triangles")
    return output
