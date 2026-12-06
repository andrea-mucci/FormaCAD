"""Independent acceptance checks for the Gen-34 centered plate tool contract.

STL is checked against analytic surfaces in mm. STEP is reimported and compared
by two Boolean differences. These are plate-specific checks, not a general
self-intersection test or a guarantee of manufacturability.
"""

import math
from pathlib import Path

import numpy as np

if __package__:
    from . import organic16_mesh as mesh
else:  # The isolated inspector mounts only these two source files.
    import organic16_mesh as mesh


def _bounded(path):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 32 * 1024**2:
        raise ValueError("missing, empty, linked or oversized artifact")
    return path


def _mesh(path, size, radius, volume, errors):
    triangles = mesh.read_mesh(_bounded(path).read_bytes(), ".stl")
    measured, _, _ = mesh.inspect(triangles)
    measured.pop("normalized_sha256")
    # On a closed triangular surface E = 3F/2. mesh.inspect has already
    # established connectedness, orientability and manifold vertex links.
    genus = 1 - (measured["vertices"] - measured["faces"] // 2) // 2
    measured["genus"] = genus
    if genus != int(radius > 0):
        errors.append("STL tunnel count")
    tol = max(1e-4, float(size.max()) * 2e-6)
    if not np.allclose(measured["extent_mm"], size, atol=tol, rtol=0):
        errors.append("STL dimensions")
    if np.max(np.abs(measured["center_mm"])) > tol:
        errors.append("STL placement")
    if not math.isclose(measured["volume_mm3"], volume, rel_tol=0.002):
        errors.append("STL volume")
    w, length, height = size
    area = 2 * (w * length - math.pi * radius**2 + height * (w + length + math.pi * radius))
    if not math.isclose(measured["area_mm2"], area, rel_tol=0.002):
        errors.append("STL surface area")
    # Every triangle must lie in one box plane or on the bore. Looking only
    # at vertices would accept long chords through the intended opening.
    planar = np.zeros(len(triangles), dtype=bool)
    for side in (-size / 2, size / 2):
        planar |= (np.abs(triangles - side) <= tol).all(axis=1).any(axis=1)
    walls = triangles[~planar, :, :2]
    if len(walls) and radius:
        edges = np.roll(walls, -1, axis=1) - walls
        denom = (edges * edges).sum(axis=2)
        t = np.clip(-(walls * edges).sum(axis=2) / np.where(denom, denom, 1), 0, 1)
        nearest = walls + t[:, :, None] * edges
        error = max(
            np.linalg.norm(walls, axis=2).max() - radius,
            radius - np.linalg.norm(nearest, axis=2).min(),
        )
        measured["bore_max_error_mm"] = float(error)
        if error > max(tol, 0.005 * radius):
            errors.append("STL bore position or radius")
    elif len(walls) or radius:
        errors.append("STL unexpected surface or absent bore")
    return measured


def _step(path, size, radius, volume, errors):
    import cadquery as cq

    items = cq.importers.importStep(str(_bounded(path))).vals()
    if len(items) != 1 or not items[0].isValid() or len(items[0].Solids()) != 1:
        raise ValueError("expected one valid solid")
    actual = items[0]
    if len(actual.Faces()) != len(actual.Solids()[0].Faces()):
        raise ValueError("unexpected detached surfaces")
    expected = cq.Workplane("XY").box(*size)
    if radius:
        expected = expected.faces(">Z").workplane().hole(2 * radius)
    target = expected.val()
    delta = [target.cut(actual), actual.cut(target)]
    if not all(shape.isValid() for shape in delta):
        raise ValueError("invalid Boolean difference")
    difference = sum(abs(shape.Volume()) for shape in delta)
    measured = actual.Volume()
    if not math.isfinite(measured) or not math.isfinite(difference):
        raise ValueError("nonfinite volume")
    if abs(measured - volume) > volume * 1e-6:
        errors.append("STEP volume")
    # Scale the tolerance to the smaller feature so even a narrow misplaced
    # bore cannot be masked by a large plate.
    scale = min(volume, math.pi * radius**2 * size[2]) if radius else volume
    if difference > scale * 1e-5:
        errors.append("STEP symmetric difference")
    return dict(volume_mm3=measured, difference_mm3=difference)


def inspect(work: Path, spec: dict) -> dict:
    """Return JSON-safe measurements and fail closed on unreadable artifacts."""
    errors = []
    result = dict(ok=False, errors=errors)
    try:
        size = np.array([spec[key] for key in ("width", "length", "thickness")], dtype=float)
        diameter = float(spec["diameter"])
        if not (
            size.shape == (3,)
            and np.all((size > 0) & (size <= 1e6))
            and 0 <= diameter < min(size[:2])
        ):
            raise ValueError("invalid dimensions")
    except (KeyError, TypeError, ValueError, OverflowError):
        errors.append("invalid plate specification")
        return result
    radius = diameter / 2
    volume = float((size[0] * size[1] - math.pi * radius**2) * size[2])
    result["expected_volume_mm3"] = volume
    for suffix, check in (("stl", _mesh), ("step", _step)):
        path = Path(work) / ("part." + suffix)
        if suffix == "step" and not (path.exists() or path.is_symlink()):
            continue
        try:
            result[suffix] = check(path, size, radius, volume, errors)
        except Exception as exc:
            # Native importers can include private filesystem paths in errors.
            reason = (
                str(exc) if suffix == "stl" and isinstance(exc, ValueError) else type(exc).__name__
            )
            errors.append(f"{suffix.upper()} inspection failed ({reason})")
    result["ok"] = not errors
    return result
