"""Paired native-resolution sibling evidence, with supplied pose and dimensions."""

from collections import Counter
import numpy as np

from formacad.data import camera, readable
from formacad.eval import detail_study, scan_frame
from formacad.kernel import program
from formacad.kernel.axial_program import require
from formacad.solvers import program_fit, type_search

START = 74_100_000
COUNT = 500
BINS = ("<8", "8-16", "16+")
FAMILIES = {
    "blind": "flat/point",
    "point": "flat/point",
    "counterbore": "step",
    "countersink": "step",
}


def size(row, pitch):
    key = detail_study.size(row, pitch)
    return key if key in BINS else "16+"


def native256(triangles, frame):
    """Tile the common field with four half-pitch, directly raycast quadrants.

    Four translated frames cover all six projections. Depth remains in the original frame.
    """
    center = np.asarray(frame["center_mm"])
    pitch = float(frame["pitch_mm"]) / 2
    result = dict(center_mm=center.copy(), pitch_mm=np.asarray(pitch))
    for prefix in camera.VIEWS:
        result[prefix + "depth_mm"] = np.empty((3, 256, 256), np.float32)
        result[prefix + "mask"] = np.empty((3, 256, 256), bool)
    # Four cube corners with even parity cover all four quadrants of each projection.
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        signs = np.array([sx, sy, sx * sy])
        shift = signs * 64 * pitch
        tile = camera.render(triangles, dict(center_mm=center + shift, pitch_mm=pitch))
        for axis in range(3):
            y, x = [128 * int(signs[(axis + i) % 3] > 0) for i in (2, 1)]
            area = axis, slice(y, y + 128), slice(x, x + 128)
            for prefix in camera.VIEWS:
                mask = tile[prefix + "mask"][axis]
                result[prefix + "mask"][area] = mask
                result[prefix + "depth_mm"][area] = np.where(
                    mask, tile[prefix + "depth_mm"][axis] + shift[axis], 0
                )
    return result


def compare(obs, truth, other):
    """Gen-59 capped absolute residual on ALL differing rays, no checkerboard or deadband."""
    actual, seen = obs
    a, ma = truth
    b, mb = other
    use = (ma != mb) | (ma & mb & (a != b))
    if not use.any():
        return dict(rays=0, margin=0.0)

    def loss(depth, mask):
        gap = np.where(
            mask != seen, 3.0, np.where(mask, np.minimum(np.abs(depth - actual), 3.0), 0.0)
        )
        return float(gap[use].mean())

    good, bad = loss(a, ma), loss(b, mb)
    return dict(rays=int(use.sum()), margin=(bad - good) / max(good, bad, 1e-12))


def oracle(index):
    require(START <= index < START + COUNT, "wrong control index")
    seed = [60, index]
    code, tri = readable.sample(index)
    positions = [i for i, row in enumerate(code) if row[0] in FAMILIES]
    if not positions:
        return []
    matrix, shift = scan_frame.pose(tri, seed)
    _, scanned, low = scan_frame.capture(code, tri, seed)
    high = native256(scanned, low)
    # Same per-design sigma and dropout rate at both resolutions, fresh pixel draws
    # from the same sampler seed. Pixel centres do not coincide between grids.
    pairs = [
        (program_fit.observed(readable.noisy(clean, seed)), program_fit.observed(clean))
        for clean in (low, high)
    ]
    rows = []
    for i in positions:
        kind = code[i][0]
        record = dict(kind=kind, family=FAMILIES[kind], size=size(code[i], float(low["pitch_mm"])))
        swap = [row.copy() for row in code]
        swap[i][0] = type_search.SIBLING[kind]
        try:
            alt = program.triangles(swap) @ matrix.T + shift
        except (ValueError, RuntimeError) as error:
            record["failed"] = type(error).__name__
        else:
            for name, (obs, truth), render in zip(
                ("128", "256"), pairs, (camera.render, native256), strict=True
            ):
                record[name] = compare(obs, truth, program_fit.observed(render(alt, low)))
        rows.append(record)
    return rows


def summary(designs):
    require(len(designs) == COUNT, "incomplete oracle")
    bins = {family + "/" + key: Counter(n=0) for family in set(FAMILIES.values()) for key in BINS}
    for rows in designs:
        for record in rows:
            out = bins[record["family"] + "/" + record["size"]]
            out["n"] += 1
            if "failed" in record:
                out["failed"] += 1
                continue
            for name in ("128", "256"):
                item = record[name]
                out[name] += int(item["margin"] > 0)
                out[name + "_strong"] += int(item["margin"] > 0.20)
                out[name + "_invisible"] += int(item["rays"] == 0)
    tiny = bins["step/<8"]
    n = tiny["n"]
    require(n > 0, "empty Rule 5 denominator")
    run = 100 * tiny["256"] >= 85 * n and 100 * (tiny["256"] - tiny["128"]) >= 15 * n
    return dict(designs=len(designs), bins=bins, matched_pair=run)


def _matches(actual, predicted):
    """Match operations once by location, independent of the predicted type.

    Compare centres on a common face, allowing any pattern instance to anchor
    a match. Maximize cardinality, then minimize distance. A centre must be
    within half the reference opening span or 2 mm, whichever is larger.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    costs = np.full((len(actual), len(predicted)), 1e6)

    def centres(group):
        return [row[2:4] for row in readable.copies(group)]

    for i, group in enumerate(actual):
        row = group[0]
        width = (
            row[6]
            if row[0] in ("counterbore", "countersink")
            else max(row[4:6])
            if row[0] in ("slot", "pocket")
            else row[4]
        )
        for j, candidate in enumerate(predicted):
            if candidate[0][1] == row[1]:
                distance = cdist(centres(group), centres(candidate)).min()
                if distance <= max(2, width / 2):
                    costs[i, j] = distance
    return {
        i: predicted[j][0]
        for i, j in zip(*linear_sum_assignment(costs), strict=True)
        if costs[i, j] < 1e6
    }


def features(truth, draft, pitch):
    """K7 type recall over all truth cuts and conditional matched sibling counts.

    One repeated operation counts once. Shoulder errors count only paired step
    predictions and include sibling mistakes. Unsupported scope has no labels.
    """
    if truth is None:
        return {}
    actual, predicted = [readable.split(code)[1] for code in (truth, draft or [])]
    matches = _matches(actual, predicted)
    bins = {}
    for i, group in enumerate(actual):
        row = group[0]
        candidate = matches.get(i)
        kind = row[0]
        family = FAMILIES.get(kind)
        right = bool(candidate and candidate[0] == kind)
        sibling = bool(candidate and family and FAMILIES.get(candidate[0]) == family)
        shoulder = sibling and family == "step"
        error = abs(row[7] - candidate[7]) if shoulder else 0.0
        values = dict(
            n=1,
            right=int(right),
            matched=int(candidate is not None),
            sibling=int(sibling),
            sibling_right=int(sibling and right),
            shoulder_n=int(shoulder),
            shoulder_abs_mm=float(error),
            shoulder_over_mm=int(error > 1),
        )
        for name in (kind, family) if family else (kind,):
            bins.setdefault(name + "/" + size(row, pitch), Counter()).update(values)
    return {k: dict(v) for k, v in bins.items()}
