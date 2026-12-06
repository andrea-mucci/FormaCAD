"""Topology-aware section compression and selection using only predicted occupancy."""

from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage as ndi

import formacad.cli.topology_generation as topology_generation_module
import formacad.cli.spline_generation as spline_generation_module
import formacad.cli.field_generation as field_generation_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.kernel.sections as sections_module
import formacad.kernel.spline as spline_module
from formacad.data.sources import write
from formacad.data.mesh_io import check


def material(field, threshold):
    """Follow the dominant face-connected solid. Sealed cavities are unsupported."""
    ids, n = ndi.label(field >= threshold)
    check(n, "empty material")
    size = np.bincount(ids.ravel())[1:]
    dominant = ids == (1 + size.argmax())
    solid = ndi.binary_fill_holes(dominant, structure=np.ones((3, 3, 3)))
    return solid, dict(
        discarded_fraction=float(1 - size.max() / size.sum()),
        filled_cells=int((solid & ~dominant).sum()),
    )


def compress(solid, limit):
    """Contiguous medoids keep actual cross sections, including narrow openings."""
    n = len(solid)
    area = solid.reshape(n, -1).astype(float)
    size = area.sum(1)
    difference = size[:, None] + size[None, :] - 2 * (area @ area.T)
    counts = np.asarray([spline_generation_module.signature(mask) for mask in solid])
    # Losing a region or opening for one plane costs as much as changing 2% of it.
    difference += 0.02 * area.shape[1] * abs(counts[:, None] - counts[None, :]).sum(2)
    prefix = np.vstack((np.zeros(n), difference.cumsum(0)))
    cost = np.full((n + 1, n + 1), np.inf)
    representative = np.zeros_like(cost, dtype=int)
    for end in range(1, n + 1):
        for start in range(end):
            errors = (prefix[end] - prefix[start])[start:end]
            j = int(errors.argmin())
            cost[start, end] = errors[j] + 2
            representative[start, end] = start + j
    dp = np.full((limit + 1, n + 1), np.inf)
    parent = np.zeros_like(dp, dtype=int)
    dp[0, 0] = 0
    for k in range(1, limit + 1):
        values = dp[k - 1, :, None] + cost
        parent[k] = values.argmin(0)
        dp[k] = values.min(0)
    k = int(dp[:, n].argmin())
    cuts = [n]
    indices = []
    while k:
        end = cuts[-1]
        start = int(parent[k, end])
        indices.append(int(representative[start, end]))
        cuts.append(start)
        k -= 1
    return cuts[::-1], indices[::-1]


def regions(mask):
    # Reserve zero for the exterior. Track separate regions and enclosed voids.
    foreground, _ = ndi.label(mask)
    holes = ndi.binary_fill_holes(mask, structure=np.ones((3, 3))) & ~mask
    background, _ = ndi.label(holes, structure=np.ones((3, 3)))
    return foreground, background


def contacts(a, b):
    valid = (a > 0) & (b > 0)
    return set(zip(a[valid].tolist(), b[valid].tolist()))


def correspondence(a, b):
    """Find a bijection by maximum pixel overlap, independent of labeling order."""
    n = int(a.max())
    check(n == b.max(), "changed section count")
    overlap = np.bincount((a * (n + 1) + b).ravel(), minlength=(n + 1) ** 2).reshape(n + 1, n + 1)
    # Every region must overlap its partner more than any rival, in both directions.
    best = overlap.argmax(0)
    check(
        set(best[1:]) == set(range(1, n + 1))
        and np.array_equal(overlap.argmax(1)[best[1:]], np.arange(1, n + 1)),
        "ambiguous section correspondence",
    )
    if n:
        cols = np.arange(1, n + 1)
        chosen = overlap[best[1:], cols]
        overlap[best[1:], cols] = -1
        check(
            np.all(chosen > overlap[:, 1:].max(0)) and np.all(chosen > overlap[best[1:]].max(1)),
            "tied section correspondence",
        )
    best[0] = 0
    return best[b]


def verify_contacts(expected, actual):
    """Check lateral and inter-layer incidences on the reopened CAD raster."""
    last = None
    for a, b in zip(expected, actual, strict=True):
        src = regions(a)
        dst = tuple(correspondence(x, y) for x, y in zip(src, regions(b), strict=True))

        def adjacency(pair):
            return set().union(
                *(
                    contacts(pair[0][s], pair[1][t])
                    for s, t in (
                        (np.s_[1:, :], np.s_[:-1, :]),
                        (np.s_[:-1, :], np.s_[1:, :]),
                        (np.s_[:, 1:], np.s_[:, :-1]),
                        (np.s_[:, :-1], np.s_[:, 1:]),
                    )
                )
            )

        check(adjacency(src) == adjacency(dst), "changed opening adjacency")
        if last is not None:
            for k in (0, 1):
                check(
                    contacts(last[0][k], src[k]) == contacts(last[1][k], dst[k]),
                    "changed branch or opening connection",
                )
        last = src, dst


def build(solid, center, span, limit, folder):
    # Permit empty end planes. Never stretch the retained solid to the full box.
    z = np.flatnonzero(solid.any((1, 2)))
    start = int(z[0])
    cropped = solid[start : z[-1] + 1]
    cuts, indices = compress(cropped, limit)
    stack = cropped[indices]
    expected = spline_generation_module.tunnels(stack)
    layers = [topology_generation_module.polygons(mask, center, span) for mask in stack]
    check(
        sum(len(ring) for layer in layers for r in layer for ring in [r["outer"], *r["holes"]])
        <= 720,
        "section work limit",
    )
    levels = center[2] + span[2] * ((np.asarray(cuts) + start) / len(solid) - 0.5)
    recipe = dict(schema=sections_module.SCHEMA, layers=layers, levels_mm=levels.tolist())
    shape = sections_module.export(recipe, folder / "part.step")
    check(sections_module.genus(shape) == expected, "changed tunnel count after CAD construction")
    mesh = loft_scores_module.triangles(shape)
    spline_module.verify_sections(mesh, recipe)
    raster = field_generation_module.raster(mesh, center, span, len(solid))
    verify_contacts(stack, raster[np.asarray(indices) + start])
    write(folder / "recipe.json", recipe)
    return (
        mesh,
        expected,
        dict(cuts=[i + start for i in cuts], representatives=[i + start for i in indices]),
    )


def signatures(mask):
    return np.asarray(
        [
            spline_generation_module.signature(m)
            for axis in range(3)
            for m in np.moveaxis(mask, axis, 0)[1::3]
        ]
    )


def evidence(prob):
    smooth = ndi.gaussian_filter(prob, 0.7, mode="nearest")
    votes = []
    profiles = []
    for threshold in (0.4, 0.45, 0.5, 0.55, 0.6):
        try:
            solid, info = material(smooth, threshold)
            if info["discarded_fraction"] > 0.08:
                votes.append(None)
                continue
            profiles.append(signatures(solid))
            votes.append(spline_generation_module.tunnels(solid))
        except ValueError:
            votes.append(None)
    return smooth, votes, np.asarray(profiles)


def rank(prob, occupied, genus, votes, profiles):
    union = occupied.sum() + prob[~occupied].sum(dtype=float)
    check(union > 0, "empty union")
    overlap = float(prob[occupied].sum(dtype=float) / union)
    fraction = votes.count(genus) / len(votes)
    section = float((profiles == signatures(occupied)).all(-1).mean()) if len(profiles) else 0.0
    return dict(
        overlap=overlap,
        tunnel_support=fraction,
        section_support=section,
        score=overlap + 0.12 * fraction + 0.10 * section,
    )


def generate(prob, center, span, previous_meshes, previous_genus, folder):
    """Return the decision and only the newly built meshes. Caller persists the decision."""
    prob = np.asarray(prob, dtype=float)
    center, span = map(lambda x: np.asarray(x, dtype=float), (center, span))
    check(
        prob.shape == (64, 64, 64)
        and np.isfinite(prob).all()
        and ((prob >= 0) & (prob <= 1)).all(),
        "expected 64 cubed occupancy",
    )
    check(
        center.shape == span.shape == (3,)
        and np.isfinite([center, span]).all()
        and (span > 0).all(),
        "invalid frame",
    )
    check(
        previous_meshes.keys() == previous_genus.keys() and "fine" not in previous_meshes,
        "invalid previous candidates",
    )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    check(not (folder / "fine").exists(), "choose fresh output")
    smooth, votes, profiles = evidence(prob)
    genus = {k: int(v) for k, v in previous_genus.items()}
    report = dict(
        candidate=None,
        action="ask",
        review_required=True,
        genus=genus,
        agreement={},
        diagnostics={},
        rejections=[],
        tunnel_votes=votes,
    )
    meshes = {}
    for sigma, limit in ((0.7, 10), (1.05, 7)):
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp) / "fine"
            try:
                field = smooth if sigma == 0.7 else ndi.gaussian_filter(prob, sigma, mode="nearest")
                solid, info = material(field, 0.5)
                check(info["discarded_fraction"] <= 0.08, "multiple substantial components")
                mesh, g, bands = build(solid, center, span, limit, stage)
            except ValueError as exc:
                report["rejections"].append(f"fine {limit}: {exc}"[:200])
                continue
            stage.rename(folder / "fine")
            meshes["fine"] = mesh
            genus["fine"] = g
            report["bands"] = dict(**bands, **info, sigma=sigma)
            break
    for name, mesh in {**previous_meshes, **meshes}.items():
        try:
            occupied = field_generation_module.raster(mesh, center, span, len(prob))
            metrics = rank(prob, occupied, genus[name], votes, profiles)
        except ValueError as exc:
            report["rejections"].append(f"ranking {name}: {exc}"[:200])
            continue
        report["diagnostics"][name] = metrics
        report["agreement"][name] = metrics["score"]
    if report["agreement"]:
        report["candidate"] = max(report["agreement"], key=report["agreement"].get)
        report["action"] = "review"
    report["topology_disagreement"] = None in votes or len(set(votes + list(genus.values()))) != 1
    return report, meshes


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "generate24": "topology_generation_module",
        "generate25": "spline_generation_module",
        "generate26": "field_generation_module",
        "scan": "loft_scores_module",
        "cad": "sections_module",
        "spline25": "spline_module",
    },
)
