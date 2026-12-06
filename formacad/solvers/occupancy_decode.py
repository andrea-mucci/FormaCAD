"""Fit smooth editable walls and protect supported openings when replacing prior CAD."""

from pathlib import Path
import tempfile

import contourpy
import numpy as np
from scipy import ndimage as ndi

import formacad.cli.spline_generation as spline_generation_module
import formacad.cli.field_generation as field_generation_module
import formacad.solvers.spatial_decode as spatial_decode_module
import formacad.cli.isolation as isolation_module
import formacad.kernel.section_loft as section_loft_module
import formacad.kernel.sections as sections_module
from formacad.data.mesh_io import check


def residuals(detail):
    """Center each octet so fine observations perturb location without shifting its mean."""
    result = np.zeros((64, 64, 64, 2, 2), dtype=np.float32)
    if detail is None:
        return result
    ids, children = map(np.asarray, detail)
    check(
        ids.ndim == 1
        and ids.dtype.kind in "iu"
        and len(np.unique(ids)) == len(ids)
        and np.all(ids < 64**3)
        and np.all(ids >= 0)
        and children.shape == (len(ids), 2, 2, 2)
        and np.isfinite(children).all()
        and ((children >= 0) & (children <= 1)).all(),
        "invalid child observations",
    )
    xy = children.mean(axis=1)
    result.reshape(-1, 2, 2)[ids] = xy - xy.mean((1, 2), keepdims=True)
    return result


def profile(field, mask, offsets, weight=0.5):
    # Enforce the chosen component before interpolation. Blend observed child
    # differences with the interpolated contour only where detail is available.
    clean = np.where(mask, np.maximum(field, 0.501), np.minimum(field, 0.499))
    values = ndi.zoom(clean, 2, order=1, mode="nearest", grid_mode=True)
    delta = offsets.transpose(0, 2, 1, 3).reshape(values.shape)
    return np.clip(values + weight * delta, 0, 1)


def contours(values, center, span):
    # Reflect around the isovalue at the box edge, keeping clipped walls on the box.
    border = np.pad(values, 1, mode="edge")
    for edge in (0, -1):
        border[edge, :] = np.minimum(0.499, 1 - border[edge, :])
        border[:, edge] = np.minimum(0.499, 1 - border[:, edge])
    u = (np.arange(len(border)) - 0.5) / len(values) - 0.5
    generator = contourpy.contour_generator(
        x=center[0] + span[0] * u,
        y=center[1] + span[1] * u,
        z=border.T,
        fill_type="OuterOffset",
    )
    paths, offsets = generator.filled(0.5, 2.0)
    regions = []
    for path, starts in zip(paths, offsets, strict=True):
        rings = []
        for start, end in zip(starts, starts[1:]):
            ring = sections_module.corners(
                path[start : end - 1], 40, tolerance=min(span[:2]) * 0.0015, minimum=3
            )
            rings.append(
                (ring if sections_module.signed(ring) > 0 else ring[::-1]).round(8).tolist()
            )
        regions.append(dict(outer=rings[0], holes=rings[1:]))
    return regions


def section(field, mask, offsets, center, span):
    """Use the least restrictive reconstruction that preserves this section."""
    expected = spline_generation_module.signature(mask)
    for mode, weight in (("native", 0.5), ("damped", 0.125), ("parent_sign", 0.125)):
        values = profile(field, mask, offsets, weight)
        if mode == "parent_sign":
            # Keep continuous distances from the threshold, but suppress local
            # sign changes that would split a branch or punch a spurious opening.
            inside = mask.repeat(2, 0).repeat(2, 1)
            distance = np.maximum(abs(values - 0.5), 0.01)
            values = 0.5 + np.where(inside, distance, -distance)
        try:
            layer = contours(values, center, span)
            check(
                expected == (len(layer), sum(len(r["holes"]) for r in layer)),
                "contour changed section topology",
            )
            sections_module.validate(
                dict(schema=sections_module.SCHEMA, levels_mm=[0, 1], layers=[layer])
            )
        except ValueError:
            if mode == "parent_sign":
                raise
            continue
        return layer, mode


def build(smooth, detail, center, span, folder, timeout):
    solid, info = spatial_decode_module.material(smooth, 0.5)
    check(info["discarded_fraction"] <= 0.08, "multiple substantial components")
    check(not info["filled_cells"], "sealed cavity in estimated material")
    genus = spline_generation_module.tunnels(solid)
    active = np.flatnonzero(solid.any((1, 2)))
    start = int(active[0])
    cuts, indices = spatial_decode_module.compress(solid[start : active[-1] + 1], 12)
    indices = [i + start for i in indices]
    cuts = [i + start for i in cuts]
    stack = solid[indices]
    check(spline_generation_module.tunnels(stack) == genus, "compression changed tunnel count")
    layers = []
    modes = []
    for i in indices:
        layer, mode = section(smooth[i], solid[i], detail[i], center, span)
        layers.append(layer)
        modes.append(mode)
    levels = center[2] + span[2] * (np.asarray(cuts) / 64 - 0.5)
    recipe = dict(
        schema=sections_module.SCHEMA,
        layers=layers,
        levels_mm=levels.tolist(),
        mesh_policy=section_loft_module.RETRY_POLICY,
    )
    sections_module.validate(recipe)
    if timeout is None:
        mesh, g = section_loft_module.generate(recipe, folder, genus)
    else:
        mesh, g = isolation_module.generate(recipe, folder, genus, timeout)
    check(g == genus, "loft changed tunnel count")
    raster = field_generation_module.raster(mesh, center, span, 64)
    spatial_decode_module.verify_contacts(stack, raster[indices])
    return mesh, g, raster, dict(**info, cuts=cuts, representatives=indices, contour_modes=modes)


def probes(smooth):
    """Keep only openings and separate branches supported across a threshold interval."""
    result = []
    for axis in range(3):
        for i, plane in enumerate(np.moveaxis(smooth, axis, 0)):
            if i % 3 != 1:
                continue
            low = spatial_decode_module.regions(plane >= 0.4)
            high = spatial_decode_module.regions(plane >= 0.6)
            for k, (a, b) in enumerate(zip(low, high, strict=True)):
                if a.max() < (2 if k == 0 else 1):
                    continue
                try:
                    spatial_decode_module.correspondence(a, b)
                except ValueError:
                    continue
                # The smaller extent is the material or opening core supported at both cutoffs.
                result.append((axis, i, k, b if k == 0 else a))
    return result


def retained(raster, protected):
    matched = []
    for axis, i, k, expected in protected:
        actual = spatial_decode_module.regions(np.moveaxis(raster, axis, 0)[i])[k]
        try:
            mapped = spatial_decode_module.correspondence(expected, actual)
        except ValueError:
            matched.append(False)
            continue
        counts = np.bincount(expected.ravel())[1:]
        overlap = np.bincount(expected[expected == mapped], minlength=len(counts) + 1)[1:]
        matched.append(bool(np.all(2 * overlap >= counts)))
    return matched


def choose(metrics, genus, previous):
    """Preserve each supported slice match and require strong evidence to change genus."""
    prior = metrics.get(previous)
    for name, m in metrics.items():
        m["eligible"] = True
        if name == previous:
            continue
        if previous is None:
            m["eligible"] = name == "curved" and m["tunnel_support"] >= 0.8 and all(m["retained"])
        elif prior is None:
            m["eligible"] = False
        else:
            different = genus[name] != genus[previous]
            m["eligible"] = (
                (not different or (m["tunnel_support"] == 1 and m["overlap"] >= prior["overlap"]))
                and m["overlap"] >= prior["overlap"] - 0.003
                and all(not a or b for a, b in zip(prior["retained"], m["retained"], strict=True))
            )
    names = [k for k, m in metrics.items() if m["eligible"]]
    # Preserve the previous choice on ties. A failed comparison also leaves it intact.
    return max(names, key=lambda k: (metrics[k]["score"], k == previous), default=previous)


def generate(
    prob,
    center,
    span,
    previous_meshes,
    previous_genus,
    previous_choice,
    folder,
    *,
    detail=None,
    timeout=75,
):
    prob, center, span = [np.asarray(x, dtype=float) for x in (prob, center, span)]
    check(
        prob.shape == (64,) * 3 and np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all(),
        "expected 64 cubed occupancy",
    )
    check(
        center.shape == span.shape == (3,)
        and np.isfinite([center, span]).all()
        and (span > 0).all(),
        "invalid frame",
    )
    check(
        previous_meshes.keys() == previous_genus.keys()
        and "curved" not in previous_meshes
        and (previous_choice is None or previous_choice in previous_meshes),
        "invalid prior",
    )
    check(timeout is None or (type(timeout) is int and timeout > 0), "invalid timeout")
    offsets = residuals(detail)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    check(not (folder / "curved").exists(), "choose fresh output")
    smooth, votes, profiles = spatial_decode_module.evidence(prob)
    protected = probes(smooth)
    genus = {k: int(v) for k, v in previous_genus.items()}
    diagnostics = {}
    rejected = []
    report = dict(
        previous=previous_choice,
        genus=genus,
        tunnel_votes=votes,
        diagnostics=diagnostics,
        protected_probes=[[axis, i, k] for axis, i, k, _ in protected],
        rejections=rejected,
        review_required=True,
        child_parents=0 if detail is None else len(detail[0]),
        timeout_seconds=timeout,
    )
    meshes = {}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        dest = Path(tmp) / "curved"
        try:
            mesh, g, raster, bands = build(smooth, offsets, center, span, dest, timeout)
        except ValueError as exc:
            rejected.append(f"curved: {exc}"[:240])
        else:
            dest.rename(folder / "curved")
            meshes["curved"] = mesh
            genus["curved"] = g
            report["bands"] = bands
    for name, mesh in {**previous_meshes, **meshes}.items():
        try:
            occupied = (
                raster
                if name == "curved"
                else field_generation_module.raster(mesh, center, span, 64)
            )
            m = spatial_decode_module.rank(prob, occupied, genus[name], votes, profiles)
            matches = retained(occupied, protected)
            support = sum(matches) / max(1, len(matches))
            m.update(retained=matches, protected_support=support)
            m["score"] = (
                m["overlap"]
                + 0.025 * m["section_support"]
                + 0.015 * m["tunnel_support"]
                + 0.025 * support
                + (0.003 if name == "curved" else 0)
            )
            diagnostics[name] = m
        except ValueError as exc:
            rejected.append(f"ranking {name}: {exc}"[:240])
    choice = choose(diagnostics, genus, previous_choice)
    overlap = max(diagnostics, key=lambda k: diagnostics[k]["overlap"], default=None)
    report.update(
        candidate=choice,
        overlap_only=overlap,
        action="review" if choice else "ask",
        agreement={k: m["score"] for k, m in diagnostics.items()},
        topology_disagreement=(
            None in votes
            or len(set(votes + list(genus.values()))) != 1
            or choice not in diagnostics
            or not all(diagnostics[choice]["retained"])
        ),
    )
    return report, meshes


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "generate25": "spline_generation_module",
        "generate26": "field_generation_module",
        "old": "spatial_decode_module",
        "isolated26": "isolation_module",
        "loft26": "section_loft_module",
        "cad": "sections_module",
    },
)
