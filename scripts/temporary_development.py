"""Reproduce synthetic rescans and CPU development drafts in a temporary private tree.

Run prepare first. Before scoring, independently compare the generated capture
digests, source digests and trusted checkpoint digest against the local originals.
Use a fresh scores directory per immutable checkpoint. For a final seed, supply
the arm and size from the locked local selection via --selected. That declaration
is checked again locally on import. Do not copy seals or manifests to this host.

Before import, authenticate transport and verify all digests again locally.
Keep provenance locally and reconcile the returned case files with
scripts/import_development.py. This helper never selects an arm, imports results,
runs the solver, reads a test panel or publishes a manifest.
"""

import argparse
import os
from pathlib import Path

from formacad.kernel.axial_program import require
from scripts import check_readability as check


def model_name(name, selected):
    comparisons = {check.label(a, n, 5700) for a, n in check.comparisons(True)}
    if selected is None:
        require(name in comparisons, "unknown comparison")
    else:
        require(
            selected in {f"{a}-{n}" for a in ("A", "B", "C6", "C12") for n in (96000, 192000)}
            and name in {f"{selected}-{s}" for s in check.metrics.SEEDS},
            "expected the locally selected arm, size and final seed",
        )
    arm, count, seed = name.split("-")
    return check.label(arm[0], count, seed) + ".pt", int(arm[1:]) if arm.startswith("C") else None


def directory(root, *parts):
    path = root.joinpath(*parts)
    require(path.resolve() == path, "unexpected redirected directory")
    check.folder(path)
    require(
        path.is_dir() and not any(p.is_symlink() for p in path.iterdir()),
        "unsafe working directory",
    )
    return path


def run(root, action, workers, selected=None):
    require(workers > 0, "positive worker count required")
    root = root.resolve(strict=True)
    require(not any((p / ".git").exists() for p in (root, *root.parents)), "private root required")
    panel = directory(root, "eval", "panel")
    names = sorted(check.panel_names("dev"))
    allowed = {key + ext for key in names for ext in (".npz", ".partial")}
    require(all(p.name in allowed for p in panel.iterdir()), "development captures only")
    if action == "prepare":
        require(selected is None, "selection is for final models only")
        directory(root, "train")
        jobs = ((root, *part) for part in check.plan("dev"))
        results = check.pooled(check.prepare_one, jobs, workers, check.warm)
    else:
        filename, passes = model_name(action, selected)
        checkpoint = directory(root, "models") / filename
        require(checkpoint.is_file(), "missing checkpoint")
        output = directory(root, "scores", action)
        jobs = (
            (root, output, key, check.digest(panel / (key + ".npz")), False, None) for key in names
        )
        results = check.pooled(
            check.score_one, jobs, workers, check.initialize, (checkpoint, passes)
        )
    require(sum(1 for _ in results) == len(names), "incomplete development run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", help="prepare or a model label such as A-24000-5700")
    parser.add_argument("workers", type=int)
    parser.add_argument("--selected", help="locked local arm and size, e.g. C12-96000")
    args = parser.parse_args()
    check.disable_crash_dumps()
    os.umask(0o077)
    run(**vars(args))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
