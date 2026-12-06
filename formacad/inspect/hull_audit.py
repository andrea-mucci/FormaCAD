"""Advisory checks for unsupported or missing tunnels in a proposed solid."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

import formacad.cli.profile_generation as profile_generation_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.solvers.recovery as recovery_module
import formacad.solvers.channel_repair as channel_repair_module
import formacad.kernel.sections as sections_module
from formacad.data.mesh_io import check


def gaps(mask, diagonal):
    """Areas of enclosed air components. Border-connected air is always exterior."""
    check(mask.ndim == 2 and mask.dtype == bool, "expected a boolean image")
    structure = ndi.generate_binary_structure(2, 2 if diagonal else 1)
    air = ndi.binary_fill_holes(mask, structure=structure) & ~mask
    labels, _ = ndi.label(air, structure)
    return sorted(np.bincount(labels.ravel())[1:].tolist(), reverse=True)


def evidence(masks):
    """Heuristic support interval, deliberately allowing uncertainty at pixel contacts."""
    possible = [gaps(mask, False) for mask in masks]
    clear = [gaps(mask, True) for mask in masks]
    # A single gap may appear in multiple views. Give even small or diagonally
    # occluded gaps credit for explaining a candidate handle. In the converse
    # direction require a stable, larger gap and use only the strongest view.
    return dict(
        possible_pixels=possible,
        clear_pixels=clear,
        suggested_min=max(sum(area >= 8 for area in sizes) for sizes in clear),
        suggested_max=sum(map(len, possible)),
    )


def failed(exc):
    return dict(
        accepted=False,
        reasons=["audit_unavailable"],
        error=str(exc),
        projection=dict(accepted=False, reason="audit unavailable"),
    )


def inspect(arrays, tri, tunnels=None):
    """Use only registered observations and candidate geometry. Always require review.

    Prefer the exact genus from a reopened STEP. For a triangle-only candidate
    the fallback requires one closed oriented shell, without silently welding gaps.
    """
    try:
        tri = np.asarray(tri, float)
        if tunnels is None:
            tunnels = recovery_module.source_genus(tri)
        check(type(tunnels) is int and tunnels >= 0, "invalid candidate tunnel count")
        projection = profile_generation_module.views(arrays, tri)
        support = evidence(arrays["mask"])
        reasons = []
        if not projection["accepted"]:
            reasons.append("projection_mismatch")
        if tunnels > support["suggested_max"]:
            reasons.append("unconfirmed_tunnels")
        if tunnels < support["suggested_min"]:
            reasons.append("possible_missing_tunnels")
        return dict(
            accepted=not reasons,
            reasons=reasons,
            projection=projection,
            tunnels=tunnels,
            evidence=support,
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        return failed(exc)


def review(arrays, path):
    """Screen a reopened STEP. A pass is advisory and never proves matching topology."""
    try:
        shape = channel_repair_module.reopen(path)
        return inspect(arrays, loft_scores_module.triangles(shape), sections_module.genus(shape))
    except (OSError, ValueError, RuntimeError) as exc:
        return failed(exc)


def summarize(rows):
    check(len({row["project"] for row in rows}) == len(rows), "duplicate project")
    counts = {}
    for name in ("projection", "combined"):
        table = dict(flagged_wrong=0, missed_wrong=0, flagged_correct=0, passed_correct=0)
        for row in rows:
            audit = row["audit"]
            check("error" not in audit, "audit unavailable in paired comparison")
            flagged = not (audit["projection"] if name == "projection" else audit)["accepted"]
            if row["same_genus"]:
                table["flagged_correct" if flagged else "passed_correct"] += 1
            else:
                table["flagged_wrong" if flagged else "missed_wrong"] += 1
        counts[name] = table
    return counts


def run(pair, output):
    """Compare both screens on exactly the same inherited STEP returns."""
    import formacad.kernel.grid as grid_module
    import formacad.data.sources as sources_module
    from formacad.eval.occupancy_benchmark import digest, inventory
    from formacad.cli.occupancy_generation import read
    from formacad.data.mesh_io import targets

    check(not output.exists(), "choose a fresh output")
    rows = []
    for root, baseline in pair:
        check(
            read(baseline / "manifest.json")["index"] == digest(root / "bounded/index.jsonl"),
            "wrong release",
        )
        for i, item in enumerate(grid_module.cohort(root)):
            base = baseline / f"case-{i:03}"
            check(read(base / "complete.json")["files"] == inventory(base), "changed baseline")
            if not read(base / "decision.json")["candidate"]:
                continue
            project, tri = grid_module.source(root, item)
            check(read(base / "score.json")["project"] == project, "wrong project")
            audit = review(targets(tri)[1], base / "part.step")
            check("error" not in audit, "cannot compare unavailable audit")
            same = audit["tunnels"] == recovery_module.source_genus(tri)
            rows.append(dict(project=project, audit=audit, same_genus=bool(same)))
    output.parent.mkdir(parents=True, exist_ok=True)
    sources_module.write(output, dict(summary=summarize(rows), rows=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair", nargs=2, metavar=("ROOT", "BASELINE"), type=Path, action="append", required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    run(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "generate31": "profile_generation_module",
        "loft19_eval": "loft_scores_module",
        "recovery23": "recovery_module",
        "repair29": "channel_repair_module",
        "sections23": "sections_module",
    },
)
