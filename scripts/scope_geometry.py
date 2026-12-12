"""Near-grammar development and confirmation geometry and paired capture conditions."""

import cadquery as cq
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from formacad.data import camera, readable
from formacad.eval import scan_frame
from formacad.kernel import program
from formacad.kernel.axial_program import require


FAMILIES = (
    "octagonal-pocket",
    "rounded-rectangle-pocket",
    "island-pocket",
    "drafted-pocket",
    "snowman-hole",
    "D-pocket",
    "cone-bottom-counterbore",
    "diamond-pocket",
)
SHIFTS = ("eroded", "bias", "tilt", "noise08")


def novel(i, domain):
    """Build 20 independent one-feature solids per class, with a split-specific seed."""
    require(0 <= i < 20 * len(FAMILIES), "unknown near-grammar design")
    rng = np.random.default_rng([domain, i])
    kind = FAMILIES[i // 20]
    width, length, height = rng.uniform([62, 62, 26], [96, 96, 44])
    xy = cq.Workplane("XY")
    stock = xy.box(width, length, height, centered=(True, True, False))
    radius = 8 * np.sqrt(rng.random())
    angle = rng.uniform(0, 2 * np.pi)
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    top = cq.Workplane("XY", origin=(x, y, height))

    if kind == "octagonal-pocket":
        diameter, depth = rng.uniform([22, 6], [30, 12])
        tool = top.polygon(8, diameter).extrude(-depth)
    elif kind == "rounded-rectangle-pocket":
        a, b, depth = rng.uniform([26, 16, 6], [36, 22, 12])
        tool = top.rect(a, b).extrude(-depth).edges("|Z").fillet(rng.uniform(0.30, 0.40) * b)
    elif kind == "island-pocket":
        a, b, depth, radius = rng.uniform([30, 26, 6, 4], [40, 34, 10, 6])
        tool = top.rect(a, b).circle(radius).extrude(-depth)
    elif kind == "drafted-pocket":
        a, b, depth = rng.uniform([16, 14, 7], [24, 20, 11])
        expansion = 2 * depth * np.tan(np.deg2rad(15))
        tool = (
            top.rect(a + expansion, b + expansion)
            .workplane(offset=-depth)
            .rect(a, b)
            .loft(ruled=True)
        )
    elif kind == "snowman-hole":
        large, small, depth = rng.uniform([5, 3.5, 8], [7, 5, 14])
        # Each lobe has visible wall and floor. The centre separation leaves an overlap.
        tool = (
            top.circle(large)
            .extrude(-depth)
            .union(top.center(0.8 * (large + small), 0).circle(small).extrude(-0.6 * depth))
        )
    elif kind == "D-pocket":
        radius, depth = rng.uniform([7, 8], [10, 14])
        flat = 0.55 * radius
        clip = (
            top.center((flat - radius) / 2, 0).rect(radius + flat, 2 * radius + 1).extrude(-depth)
        )
        tool = top.circle(radius).extrude(-depth).intersect(clip)
    elif kind == "cone-bottom-counterbore":
        radius, shoulder, extra = rng.uniform([7, 4, 8], [9, 6, 12])
        pilot = 0.5 * radius
        tip = cq.Solid.makeCone(
            pilot,
            0,
            pilot / np.tan(np.deg2rad(59)),
            cq.Vector(x, y, height - shoulder - extra),
            cq.Vector(0, 0, -1),
        )
        tool = (
            top.circle(radius)
            .extrude(-shoulder)
            .union(top.circle(pilot).extrude(-shoulder - extra))
            .union(tip)
        )
    else:
        side, depth = rng.uniform([16, 6], [24, 10])
        tool = top.rect(side, side).extrude(-depth).rotate((x, y, 0), (x, y, 1), 45)

    shape = stock.cut(tool).val().translate(tuple(rng.uniform(-25, 25, 3)))
    require(
        shape.isValid()
        and len(shape.Solids()) == 1
        and 0 < shape.Volume() < width * length * height,
        "invalid near-grammar solid",
    )
    return program.tessellate(shape)


def _tilted(code, tri, seed, rng):
    """Replace residual tilt by 3–5 degrees; preserve yaw and motion of the stock centre."""
    ordinary, shift = scan_frame.pose(tri, seed)
    center = scan_frame._center(tri)
    # Swing-twist decomposition about world Z, as used for scan-frame labels.
    _, _, z, w = Rotation.from_matrix(ordinary).as_quat()
    yaw = Rotation.from_euler("z", 2 * np.arctan2(z, w))
    swing = (Rotation.from_matrix(ordinary) * yaw.inv()).as_rotvec()[:2]
    direction = (
        np.r_[swing / np.linalg.norm(swing), 0]
        if np.linalg.norm(swing) > 1e-12
        else np.array([1.0, 0.0, 0.0])
    )
    rotation = Rotation.from_rotvec(direction * np.deg2rad(rng.uniform(3, 5))) * yaw
    matrix = rotation.as_matrix()
    shift = ordinary @ center + shift - matrix @ center
    target = tri @ matrix.T + shift
    span = np.ptp(target, axis=(0, 1))
    frame = dict(
        center_mm=5 * np.round(scan_frame._center(target) / 5),
        pitch_mm=5 * np.ceil((max(span) + 8) / 5) / 126,
    )
    return scan_frame.label(code, matrix, shift), target, camera.render(target, frame)


def shifted(code, original_tri, seed, kind):
    require(kind in SHIFTS, "unknown additional condition")
    rng = np.random.default_rng([61, 7, *seed])
    if kind == "tilt":
        label, target, clean = _tilted(code, original_tri, seed, rng)
    else:
        label, target, clean = scan_frame.capture(code, original_tri, seed)
    return label, target, perturb(clean, seed, kind)


def perturb(clean, seed, kind):
    """Apply one new capture condition to its already-rendered pose."""
    require(kind in SHIFTS, "unknown additional condition")
    obs = readable.noisy(clean, seed)
    if kind == "tilt":
        return obs
    rng = np.random.default_rng([61, 7, *seed])
    sigma = readable._rng(1, seed).uniform(0.05, 0.5)
    for prefix in camera.VIEWS:
        for depth, mask, original, support in zip(
            obs[prefix + "depth_mm"],
            obs[prefix + "mask"],
            clean[prefix + "depth_mm"],
            clean[prefix + "mask"],
            strict=True,
        ):
            if kind == "eroded":
                # Erode the clean silhouette before dropout, not every missing ray.
                mask &= ndimage.binary_erosion(support)
                depth[~mask] = 0
            elif kind == "bias":
                field = ndimage.gaussian_filter(rng.normal(size=mask.shape), 12)
                field = (field - field[mask].mean()) * (0.25 / field[mask].std())
                depth[mask] += rng.uniform(-0.4, 0.4) + field[mask]
            elif kind == "noise08":
                depth[mask] = original[mask] + (depth[mask] - original[mask]) * (0.8 / sigma)
    return obs
