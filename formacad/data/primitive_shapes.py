"""Closed radial meshes with explicit editable profile, proportions and surface parameters."""

from itertools import product

import numpy as np

# Radii from the bottom pole to the top. Each profile is piecewise linear in z.
PROFILES = {
    "ball": [0, 0.6, 0.8, 0.92, 0.98, 1, 0.98, 0.92, 0.8, 0.6, 0],
    "pear": [0, 0.75, 0.96, 1, 0.95, 0.81, 0.64, 0.48, 0.36, 0.27, 0],
    "acorn": [0, 0.37, 0.58, 0.70, 0.76, 0.80, 0.81, 1, 0.92, 0.68, 0],
    "hourglass": [0, 0.97, 1, 0.76, 0.47, 0.37, 0.47, 0.76, 1, 0.97, 0],
    "mushroom": [0, 0.44, 0.40, 0.33, 0.32, 0.35, 1, 0.97, 0.84, 0.60, 0],
    "spindle": [0, 0.20, 0.40, 0.61, 0.81, 1, 0.81, 0.61, 0.40, 0.20, 0],
}
ASPECT = {"squat": 0.56, "balanced": 1.0, "tall": 1.72}
TWIST = {"smooth": 0.0, "fluted": 0.0, "twisted": 2.4}
ALIASES = dict(
    zip(
        [*PROFILES, *ASPECT, *TWIST],
        (
            "sphere",
            "teardrop",
            "nut",
            "waist",
            "toadstool",
            "seed",
            "flat",
            "medium",
            "elongated",
            "plain",
            "ribbed",
            "spiral",
        ),
        strict=True,
    )
)
CLASSES = tuple(product(PROFILES, ASPECT, TWIST))


def unseen(key):
    """Withhold one aspect per profile and texture, while retaining every attribute."""
    p, a, t = key
    return list(ASPECT).index(a) == (list(PROFILES).index(p) + list(TWIST).index(t)) % 3


def caption(key, variant):
    p, a, t = key
    if variant == 0:
        return f"a {a} {t} {p}"
    if variant == 1:
        return f"make the {ALIASES[p]} {ALIASES[a]} with a {ALIASES[t]} surface"
    if variant == 2:
        return f"design a {ALIASES[t]} {p} with {a} proportions"
    return f"could you give the {ALIASES[p]} a {t} finish and keep it {ALIASES[a]}"


def dimensions(proportion, variant):
    width = (32.0, 40.0, 52.0, 46.0)[variant]
    return width, width * ASPECT[proportion] * (0.92, 1.08, 0.97, 1.02)[variant]


def radial(profile, texture, width_mm, height_mm, *, relief=0.13, phase=0.0, sectors=24):
    """Return outward triangles, with a centered footprint and base at z=0."""
    values = np.array([width_mm, height_mm, relief, phase], dtype=float)
    if (
        not np.isfinite(values).all()
        or not 1 <= width_mm <= 1000
        or not 1 <= height_mm <= 1000
        or not 0.01 <= relief <= 0.25
        or type(sectors) is not int
        or not 16 <= sectors <= 256
    ):
        raise ValueError("Invalid radial dimensions, relief, phase or resolution")
    radii = np.array(PROFILES[profile][1:-1])[:, None]
    z = np.arange(1, 10)[:, None] / 10.0
    theta = np.arange(sectors)[None, :] * (2 * np.pi / sectors)
    amp = 0.0 if texture == "smooth" else relief
    r = radii * (1.0 + amp * np.cos(6 * (theta - phase - TWIST[texture] * z)))
    x, y = r * np.cos(theta), r * np.sin(theta)
    scale = width_mm / max(np.ptp(x), np.ptp(y))
    rings = np.stack((x * scale, y * scale, np.broadcast_to(z * height_mm, r.shape)), axis=2)
    left, right = rings, np.roll(rings, -1, axis=1)
    bottom = np.zeros_like(left[0])
    top = bottom.copy()
    top[:, 2] = height_mm
    bands = [
        np.stack(face, axis=-2).reshape(-1, 3, 3)
        for face in (
            (bottom, right[0], left[0]),
            (left[:-1], right[:-1], left[1:]),
            (right[:-1], right[1:], left[1:]),
            (top, left[-1], right[-1]),
        )
    ]
    return np.concatenate(bands)


def mesh(profile, proportion, texture, variant):
    return radial(
        profile,
        texture,
        *dimensions(proportion, variant),
        relief=(0.12, 0.15, 0.14, 0.135)[variant],
        phase=(0.0, 0.1, -0.1, 0.04)[variant],
    )
