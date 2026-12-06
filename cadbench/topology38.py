"""Review-only multiscale topology selection for registered occupancy fields."""

import argparse
from collections import Counter
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi

from . import generate26, loft19_eval, organic16, organic37, organic37_capture
from . import organic37_field
from .organic16_mesh import BINARY_LIMIT, check, inspect


def cleanup(p):
    """Only suppress weak, small islands and enclosed bubbles. Never bridge shells."""
    q = p >= 0.5
    labels, n = ndi.label(q)
    check(n, "empty field")
    main = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    body = labels == main
    islands = q & ~body
    # Complementary connectivity lets even a diagonal vent stay open.
    filled = ndi.binary_fill_holes(body, structure=np.ones((3,) * 3, bool))
    bubbles = filled & ~body
    check((islands | bubbles).sum() <= 0.01 * body.sum(), "substantial islands or cavities")
    check(not (p[islands] >= 0.9).any(), "strong disconnected material")
    check(not (p[bubbles] <= 0.1).any(), "strong enclosed void")
    out = p.copy()
    out[islands] = 0
    out[bubbles] = 1
    return out, dict(islands=int(islands.sum()), bubbles=int(bubbles.sum()))


def guards(p):
    """Protect strong interior samples and the cores of visible axial apertures."""
    material = ndi.binary_erosion(p >= 0.9)
    empty = ndi.binary_erosion(p <= 0.1)
    rays = []
    for axis in range(3):
        shadow = (p >= 0.5).any(axis)
        holes = ndi.binary_fill_holes(shadow) & ~shadow
        core = ndi.binary_erosion(holes) & (p <= 0.1).all(axis)
        rays.append(int(core.sum()))
        empty |= np.expand_dims(core, axis)
    return material, empty, rays


def agreement(mask, p, protected):
    material, empty, _ = protected
    check(mask[material].all(), "lost material core")
    check(not mask[empty].any(), "blocked void or opening")
    raw = p >= 0.5
    iou = float((mask & raw).sum() / (mask | raw).sum())
    check(iou >= 0.85, "excessive field drift")
    return iou


def candidates(p, center, span, protected, report, settings):
    clean, report["cleanup_cells"] = cleanup(p)
    candidates = []
    for sigma, level in settings:
        row = dict(sigma=sigma, level=level)
        report["scales"].append(row)
        try:
            q = ndi.gaussian_filter(clean, sigma, mode="nearest")
            # Move the requested level to 0.5 without changing membership at 0 or 1.
            if level != 0.5:
                q = np.interp(q, [0, level, 1], [0, 0.5, 1])
            q, row["cleanup_cells"] = cleanup(q)
            row["field_iou"] = agreement(q >= 0.5, p, protected)
            tri = organic37_field.surface(q, center, span, 0)
            row["tunnels"] = organic37.genus(inspect(tri, limit=BINARY_LIMIT)[0])
            candidates.append((row, tri))
        except ValueError as exc:
            row["reason"] = str(exc)
    return candidates


def build(p, center, span, stage, report, budget, tunnels):
    protected = guards(p)
    report["protected_axial_rays_zxy"] = protected[2]
    scales = (0.45, 0.75, 1.05)
    options = candidates(p, center, span, protected, report, [(s, 0.5) for s in scales])
    votes = Counter(row["tunnels"] for row, _ in options)
    if tunnels is None:
        check(votes and max(votes.values()) >= 2, "confirm the number of through tunnels")
        tunnels = votes.most_common(1)[0][0]
    else:
        # Only explore alternate isovalues after explicit confirmation.
        extra = [(0, 0.5)] + [(s, t) for s in scales for t in (0.4, 0.6)]
        options.extend(candidates(p, center, span, protected, report, extra))
    ranked = sorted(options, key=lambda pair: -pair[0]["field_iou"])
    for row, tri in ranked:
        if row["tunnels"] != tunnels:
            continue
        with tempfile.TemporaryDirectory(dir=stage) as tmp:
            path = Path(tmp) / "part.step"
            try:
                recipe = organic37.infer(tri, budget)
                shape = organic37.export(recipe, path)
                mask = generate26.raster(loft19_eval.triangles(shape), center, span, len(p))
                score = agreement(mask, p, protected)
            except (ValueError, np.linalg.LinAlgError) as exc:
                row["rejected_export"] = str(exc)
                continue
            organic16.write(stage / "recipe.json", recipe)
            path.rename(stage / "part.step")
            report.update(
                candidate="cage",
                predicted_tunnels=tunnels,
                sigma=row["sigma"],
                level=row["level"],
                reopened_field_iou=score,
            )
            return
    raise ValueError("no checked export with the requested or supported tunnel count")


def convert(source, output, budget=768, tunnels=None):
    check(not output.exists(), "choose a fresh output folder")
    check(type(budget) is int and 8 <= budget <= organic37.LIMIT, "invalid budget")
    check(tunnels is None or type(tunnels) is int and tunnels >= 0, "invalid tunnel count")
    p, center, span, report = organic37_capture.archive(source)
    p, center, span = (np.asarray(a, float) for a in (p, center, span))
    check(p.shape in ((32,) * 3, (64,) * 3) and ((p >= 0) & (p <= 1)).all(), "invalid field")
    check(
        center.shape == span.shape == (3,)
        and np.isfinite([center, span]).all()
        and (span > 0).all(),
        "invalid registration",
    )
    report.update(candidate=None, confirmed_tunnels=tunnels, scales=[])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "proposal"
        stage.mkdir(mode=0o700)
        try:
            build(p, center, span, stage, report, budget, tunnels)
        except ValueError as exc:
            report["reason"] = str(exc)
        organic16.write(stage / "decision.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=768)
    parser.add_argument("--tunnels", type=int, help="Explicitly confirmed by the designer")
    os.umask(0o077)
    print(convert(**vars(parser.parse_args())))
