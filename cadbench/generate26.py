"""Adaptive sections and learned occupancy ranking from registered observations."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi

from . import adaptive25, field26, generate24, generate25, loft26, loft19_eval as scan
from . import observations23, sections23 as cad, spline25
from .organic16 import write
from .organic16_mesh import check


def partition(prob, limit=8):
    """Minimize expected misclassified cells over contiguous constant-mask bands."""
    n = len(prob)
    check(
        prob.ndim == 3
        and n > 0
        and 1 <= limit <= n
        and np.isfinite(prob).all()
        and ((prob >= 0) & (prob <= 1)).all(),
        "invalid field",
    )
    prefix = np.concatenate(
        (np.zeros_like(prob[:1], dtype=float), np.cumsum(prob, axis=0, dtype=float))
    )
    cost = np.full((n + 1, n + 1), np.inf)
    for end in range(1, n + 1):
        mass = prefix[end] - prefix[:end]
        width = np.arange(end, 0, -1)[:, None, None]
        cost[:end, end] = np.minimum(mass, width - mass).sum((1, 2))
    dp = np.full((limit + 1, n + 1), np.inf)
    parent = np.zeros_like(dp, dtype=int)
    dp[0, 0] = 0
    for k in range(1, limit + 1):
        values = dp[k - 1, :, None] + cost
        parent[k] = values.argmin(0)
        dp[k] = values.min(0)
    # Prefer fewer bands when the gain is below two expected voxel errors.
    k = int(np.argmin(dp[:, n] + 2 * np.arange(limit + 1)))
    cuts = [n]
    while k:
        cuts.append(int(parent[k, cuts[-1]]))
        k -= 1
    return cuts[::-1]


def clean(mask):
    labels, n = ndi.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    material = (labels != 0) & (sizes[labels] >= 4)
    void = ndi.binary_fill_holes(material, structure=np.ones((3, 3))) & ~material
    holes, _ = ndi.label(void, np.ones((3, 3)))
    return material | (void & (np.bincount(holes.ravel())[holes] < 4))


def bands(prob, limit):
    cuts = partition(prob, limit)
    masks = np.stack([clean(prob[a:b].mean(0) >= 0.5) for a, b in zip(cuts, cuts[1:])])
    labels, n = ndi.label(masks)
    check(n > 0, "empty field")
    weights = np.broadcast_to(np.diff(cuts)[:, None, None], masks.shape)
    volumes = np.bincount(labels.ravel(), weights=weights.ravel())
    kept = labels == 1 + volumes[1:].argmax()
    lost = float(1 - volumes[1:].max() / volumes[1:].sum())
    check(lost <= 0.08 and kept.any((1, 2)).all(), "disconnected or missing bands")
    return cuts, kept, lost


def adaptive(prob, center, span, folder, limit):
    cuts, stack, lost = bands(prob, limit)
    genus = generate25.tunnels(stack)
    layers = [generate24.polygons(mask, center, span) for mask in stack]
    for mask, layer in zip(stack, layers, strict=True):
        check(
            generate25.signature(mask) == (len(layer), sum(len(r["holes"]) for r in layer)),
            "contour conversion changed counts",
        )
    levels = center[2] + span[2] * (np.asarray(cuts) / len(prob) - 0.5)
    recipe = dict(schema=cad.SCHEMA, layers=layers, levels_mm=levels.tolist())
    shape = cad.export(recipe, folder / "part.step")
    check(cad.genus(shape) == genus, "adaptive STEP changed tunnel count")
    mesh = scan.triangles(shape)
    spline25.verify_sections(mesh, recipe)
    write(folder / "recipe.json", recipe)
    return mesh, genus, dict(cuts=cuts, discarded_fraction=lost)


def raster(mesh, center, span, side):
    t = (mesh - center) / span + 0.5
    low, high = t[:, :, 2].min(1), t[:, :, 2].max(1)
    u = (np.arange(side) + 0.5) / side
    out = []
    for z in u:
        y, x = scan.intercepts(t[(low <= z) & (high > z)], z, u)
        events = np.zeros((side, side + 1), np.uint8)
        np.bitwise_xor.at(events, (y, np.searchsorted(u, x)), 1)
        out.append(np.bitwise_xor.accumulate(events[:, :side], axis=1).T)
    return np.asarray(out, dtype=bool)


def agreement(prob, mesh, center, span):
    occupied = raster(mesh, center, span, len(prob))
    union = occupied.sum() + prob[~occupied].sum(dtype=float)
    check(union > 0, "empty union")
    return float(prob[occupied].sum(dtype=float) / union)


def generate(arrays, attention, spline, field, output, *, loft_timeout=None):
    check(
        loft_timeout is None or (type(loft_timeout) is int and loft_timeout > 0),
        "invalid loft timeout",
    )
    _, _, _, center, span = observations23.frame(arrays)
    prob = field26.predict(field, arrays)
    profile = adaptive25.predict_registered(attention, arrays)
    output.mkdir(parents=True)
    prior, meshes = generate25.generate(arrays, profile, spline, output / "previous")
    genus = {k: prior["genus"] for k in meshes}
    report = dict(
        previous=prior.get("candidate"),
        candidate=None,
        review_required=True,
        genus=genus,
        rejections=[],
        agreement={},
    )
    for limit in (8, 5):
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / "adaptive"
            try:
                mesh, g, info = adaptive(prob, center, span, stage, limit)
            except ValueError as exc:
                report["rejections"].append(f"adaptive {limit}: {exc}"[:200])
                continue
            stage.rename(output / "adaptive")
            meshes["adaptive"] = mesh
            genus["adaptive"] = g
            report["bands"] = info
            break
    for key, path in [("adaptive", output / "adaptive"), ("polygon", output / "previous/polygon")]:
        if key not in meshes:
            continue
        recipe = json.loads((path / "recipe.json").read_text())
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / "loft"
            try:
                if loft_timeout is None:
                    mesh, g = loft26.generate(recipe, stage, genus[key])
                else:
                    from . import isolated26

                    report["loft_timeout_seconds"] = loft_timeout
                    mesh, g = isolated26.generate(recipe, stage, genus[key], loft_timeout)
                check(g == genus[key], "loft changed tunnel count")
            except ValueError as exc:
                report["rejections"].append(f"loft {key}: {exc}"[:200])
                continue
            stage.rename(output / "loft")
            meshes["loft"] = mesh
            genus["loft"] = g
            report["loft_parent"] = key
            break
    for name, mesh in meshes.items():
        try:
            report["agreement"][name] = agreement(prob, mesh, center, span)
        except ValueError as exc:
            report["rejections"].append(f"ranking {name}: {exc}"[:200])
    if report["agreement"]:
        report["candidate"] = max(report["agreement"], key=report["agreement"].get)
    report["action"] = "review" if report["candidate"] else "ask"
    report["topology_disagreement"] = len(set(genus.values())) > 1
    write(output / "decision.json", report)
    return report, meshes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    for name in ("attention", "spline", "field", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--loft-timeout", type=int, help="Optional seconds per isolated loft attempt"
    )
    args = parser.parse_args()
    os.umask(0o077)
    with np.load(args.input, allow_pickle=False) as src:
        arrays = dict(src)
    print(
        json.dumps(
            generate(
                arrays,
                adaptive25.load(args.attention),
                spline25.load(args.spline),
                field26.load(args.field),
                args.output,
                loft_timeout=args.loft_timeout,
            )[0],
            indent=2,
        )
    )
