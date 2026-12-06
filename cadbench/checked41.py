"""Rebuild a reviewed fluted channel edit and retain it only inside the supplied drawing limits."""

import argparse
import os
from pathlib import Path
import shutil
import tempfile

from . import dimensions40, inspect41, organic16
from .benchmark28 import digest
from .organic16_mesh import check


def run(folder, count, drawing, output):
    check(not output.exists(), "choose a fresh output")
    paths = dict(
        drawing=drawing,
        review=folder / "review.json",
        step=folder / "part.step",
        record=folder / "record.json",
    )
    before = {k: digest(p) for k, p in paths.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir(mode=0o700)
        proposal = stage / "proposal"
        dimensions40.revise(folder, count, proposal)
        passed = inspect41.run(proposal / "part.step", drawing, stage / "inspection.json")
        if not passed:
            shutil.rmtree(proposal)
        check(before == {k: digest(p) for k, p in paths.items()}, "changed input")
        report = dict(
            private=True,
            review_required=True,
            inputs=before,
            confirmed_through=count,
            status="review" if passed else "outside_limits",
            retained=passed,
            inspection=digest(stage / "inspection.json"),
        )
        organic16.write(stage / "decision.json", report)
        stage.rename(output)
    return report


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--confirm-through", type=int, required=True)
    for k in ("drawing", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    raise SystemExit(0 if run(a.folder, a.confirm_through, a.drawing, a.output)["retained"] else 2)
