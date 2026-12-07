"""Screen circular cuts against independent ray fits before human review.

The detector supplies approximate centers, aperture areas and categorical labels.
Nominal dimensions enter only the final comparison. No metrology guarantee.
"""

import numpy as np
from scipy import ndimage

from formacad.kernel.axial_program import require
from formacad.data import camera

LIMITS = {"diameter": 0.85, "depth": 0.40}


def cap_gap(front, depth, *, sigma=0.0):
    """Signed distance below the dominant sloped cap in the camera frame."""
    rows, cols = np.indices(front.shape)
    design = np.stack((cols, rows, np.ones_like(rows)), axis=-1)
    keep = front & (depth >= np.median(depth[front]) - 1)
    for _ in range(3):
        plane, _, rank, _ = np.linalg.lstsq(design[keep], depth[keep], rcond=None)
        require(rank == 3 and keep.sum() >= 24, "insufficient cap support")
        gap = design @ plane - depth
        keep = front & (np.abs(gap) < max(0.5, 3.5 * sigma))
    return gap


def levels(samples, count, *, sigma=0.0):
    """Select distinct supported flat levels, ignoring isolated wall returns."""
    remaining = np.sort(samples)
    found = []
    for _ in range(count):
        end = np.searchsorted(remaining, remaining + max(0.60, 4.5 * sigma))
        support = end - np.arange(len(end))
        require(support.max(initial=0) >= 4, "recapture cut floors")
        start = int(support.argmax())
        level = float(np.median(remaining[start : end[start]]))
        found.append(level)
        remaining = remaining[np.abs(remaining - level) > max(0.75, 3.5 * sigma)]
    require(len(remaining) <= max(3, len(samples) * 0.15), "unexplained floor returns")
    return sorted(found)


def diameter(xy, inside, outside, pitch, *, sparse=False):
    """Fit midpoints of adjacent inside/outside rays. Unknown pixels supply no edges."""
    edges = []
    for axis in (0, 1):
        left, right = (slice(None, -1), slice(1, None))
        if axis == 1:
            left, right = (slice(None), left), (slice(None), right)
        crosses = (inside[left] & outside[right]) | (outside[left] & inside[right])
        edges.extend((xy[left][crosses] + xy[right][crosses]) / 2)
    if sparse and 4 <= len(edges) < 8:
        # Include diagonal transitions only for undersampled rims. Both endpoints
        # still need evidence and the same angular/radial checks apply.
        for columns in ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1))):
            left, right = (slice(None, -1), columns[0]), (slice(1, None), columns[1])
            crosses = (inside[left] & outside[right]) | (outside[left] & inside[right])
            edges.extend((xy[left][crosses] + xy[right][crosses]) / 2)
    require(len(edges) >= 8, "recapture cut boundary")
    points = np.array(edges)
    design = np.column_stack((2 * points, np.ones(len(points))))
    fit, _, rank, _ = np.linalg.lstsq(design, (points**2).sum(axis=1), rcond=None)
    delta = points - fit[:2]
    angles = np.sort(np.arctan2(delta[:, 1], delta[:, 0]))
    largest_gap = np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max()
    radii = np.linalg.norm(delta, axis=1)
    require(
        rank == 3
        and np.linalg.norm(fit[:2]) <= 1.25 * pitch
        and largest_gap <= 0.8 * np.pi
        and np.max(abs(radii - radii.mean())) <= 0.90 * pitch
        and radii.mean() >= pitch,
        "incomplete or inconsistent circular boundary",
    )
    return float(2 * radii.mean())


def measure(obs, positions, tokens, labels, *, allow_rim_returns=False, sigma=0.0):
    """Estimate every independent cut dimension. Through depth follows stock height."""
    front, rear = obs["mask"][2], obs["negative_mask"][2]
    gap = cap_gap(front, obs["depth_mm"][2], sigma=sigma)
    pitch = float(obs["pitch_mm"])
    grid = np.indices(front.shape)[::-1].transpose(1, 2, 0)
    xy = obs["center_mm"][:2] + (grid - 31.5) * pitch
    distances = np.linalg.norm(xy[:, :, None, :] - positions, axis=-1)
    nearest = distances.argmin(axis=-1)
    # A solitary double miss can be dropout. Only connected voids supply through evidence.
    components, _ = ndimage.label(~front & ~rear)
    void = (components != 0) & (np.bincount(components.ravel())[components] >= 4)
    if sigma:
        void = camera.shared_void(front, rear)
    result = []
    for index, (point, token, label) in enumerate(zip(positions, tokens, labels, strict=True)):
        through, stepped = bool(label & 1), bool(label & 2)
        radius = float(token[0]) * 10
        local = (nearest == index) & (distances[:, :, index] <= radius + 1.6 * pitch)
        deep = local & front & (gap > max(0.7, 4 * sigma))
        top = local & front & (abs(gap) < max(0.5, 3.5 * sigma))
        hole = local & void
        require(through == (hole.sum() >= 4), "uncertain breakthrough")
        check_rim = allow_rim_returns and through and not stepped
        floors = (
            [] if check_rim else levels(gap[deep], int(stepped) + int(not through), sigma=sigma)
        )
        outer = diameter(xy - point, deep | hole, top, pitch, sparse=bool(sigma))
        if check_rim:
            # An inclined through wall can produce isolated deep returns in the
            # boundary pixel. Never discard an interior floor or a dense ring.
            rim = abs(distances[:, :, index] - outer / 2) <= pitch
            require(
                deep.sum() <= max(3, 0.25 * hole.sum()) and not (deep & ~rim).any(),
                "unexplained interior returns",
            )
        measured = {}
        if stepped:
            shoulder = floors[0]
            ring = deep & (abs(gap - shoulder) <= max(0.5, 3.5 * sigma))
            pilot = (deep & (gap > shoulder + max(0.5, 3.5 * sigma))) | hole
            inner = diameter(xy - point, pilot, ring | top, pitch, sparse=bool(sigma))
            require(inner < outer, "inconsistent shoulder")
            measured.update({"counterbore.diameter": outer, "counterbore.depth": shoulder})
        else:
            inner = outer
        measured["diameter"] = inner
        if not through:
            measured["depth"] = floors[-1]
        result.append(measured)
    return result


def screen(program, matches, measurements):
    for match, values in zip(matches, measurements, strict=True):
        group = program if match["group"] is None else program["groups"][match["group"]]
        expected = {"diameter": group["diameter"]}
        if not match["through"]:
            expected["depth"] = group["depth"]
        if match["counterbore"]:
            expected.update(
                {f"counterbore.{key}": value for key, value in group["counterbore"].items()}
            )
        require(values.keys() == expected.keys(), "missing cut measurement")
        require(
            all(
                abs(values[key] - value) <= LIMITS[key.split(".")[-1]]
                for key, value in expected.items()
            ),
            "cut dimension disagreement",
        )
        match["measured_mm"] = values
    return dict(
        method="cap-and-circle-v1", limits_mm=dict(LIMITS), independent_verification_required=True
    )
