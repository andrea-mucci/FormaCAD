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


def minor_span(row):
    """Minor entry span in mm, including the outer mouth of stepped holes."""
    if row[0] in ("slot", "pocket"):
        return min(row[4:6])
    if row[0] in ("counterbore", "countersink"):
        return row[6]
    return row[4]


def opening_bin(span_px):
    return ("<4", "4-6", "6-8", "8-12", "12-16", "16+")[
        sum(span_px >= edge for edge in (4, 6, 8, 12, 16))
    ]


def _assigned_cells(groups, pitch, proposals):
    """Nearest distinct same-face anchors to the labelled base operation centres.

    Compare in the physical local coordinates used for dense supervision. A
    repeat is predicted with its owning operation, so counts once throughout.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    from formacad.models import program as decoder

    side = proposals["side"]
    require(side in (8, 16) and pitch > 0, "invalid proposal grid")
    axis = ((np.arange(side) + 0.5) * (128 / side) - 64) * pitch
    x, y = np.meshgrid(axis, axis)
    xy = np.stack([x.ravel(), y.ravel()], axis=1)
    origin = np.asarray(proposals["origin_mm"])
    assigned = {}
    for view, face in enumerate(decoder.SIDE):
        ids = [i for i, group in enumerate(groups) if group[0][1] == program.FACES[face]]
        if ids:
            anchors = (xy[:, ::-1] if view in (1, 4) else xy) - origin[decoder.AXES[view]]
            owners, cells = linear_sum_assignment(cdist([groups[i][0][2:4] for i in ids], anchors))
            assigned.update(
                (ids[i], view * side**2 + cell) for i, cell in zip(owners, cells, strict=True)
            )
    return assigned


def opening_scores(truth, first, final, pitch, proposals):
    """Count first-pass and final decoded matches and dense top-K proposal recall.

    A missing prediction contributes zero on every truth cut. Decoded matches
    follow the prior one-to-one same-face metric, independent of predicted type.
    """
    if truth is None:
        return {}
    actual, coarse, fitted = [readable.split(code or [])[1] for code in (truth, first, final)]
    first_matches, final_matches = _matches(actual, coarse), _matches(actual, fitted)
    assigned = _assigned_cells(actual, pitch, proposals) if proposals else {}
    cells = proposals["cells"] if proposals else []
    if proposals:
        require(
            len(cells) == len(set(cells)) == 12
            and all(0 <= i < 6 * proposals["side"] ** 2 for i in cells),
            "invalid ranked cells",
        )
    spans = [minor_span(group[0]) / pitch for group in actual]
    bins = {}
    for i, span in enumerate(spans):
        match = final_matches.get(i)
        bins.setdefault(opening_bin(span), Counter()).update(
            n=1,
            first_found=int(i in first_matches),
            top8=int(assigned.get(i) in cells[:8]),
            top12=int(assigned.get(i) in cells),
            final_found=int(match is not None),
            final_right=int(bool(match and match[0] == actual[i][0][0])),
        )
    return dict(
        smallest=opening_bin(min(spans)) if spans else "no cuts",
        bins={key: dict(value) for key, value in bins.items()},
    )
