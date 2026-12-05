"""Exploratory replay with a frozen compact candidate using saved STEP discrepancies."""

import argparse
from collections import Counter
import os
from pathlib import Path

from . import organic16 as o, pipeline22, transfer22
from .organic16_mesh import check
from .unified19_data import read


def replay(current, previous, quality):
    check(previous["checkpoints"] == quality["checkpoints"], "different compact checkpoints")
    rows = []
    for a, b in zip(current["rows"], previous["rows"], strict=True):
        check((a["id"], a["project"]) == (b["id"], b["project"]), "different designs")
        old = next(c for c in b["candidates"] if c["name"] == "small")
        candidates = {k: a["decision"]["candidates"].get(k, {}) for k in ("unified", "corrected")}
        candidates["compact"] = {k: old[k] for k in ("features", "failure") if k in old}
        decision = pipeline22.decide(quality, candidates)
        # Compare measured overlap only after ranking by residuals.
        check(abs(old.get("iou", 0) - a["baseline"].get("iou", 0)) < 1e-7, "compact replay differs")
        key = decision["candidate"]
        ranked = (
            a["baseline"]
            if key == "compact"
            else a[key]
            if key
            else dict(failure="no viable candidate")
        )
        rows.append(dict(a, decision=decision, ranked=ranked))
    return dict(
        scope="Exploratory comparison added after inspecting transfer results. Reuses frozen residuals and matched reopened STEP measurements. Validate independently before deployment.",
        choices=dict(Counter(r["decision"]["candidate"] or "none" for r in rows)),
        rows=rows,
        **transfer22.summarize(rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("current", "previous", "quality", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    os.umask(0o077)
    current = read(a.current)
    check(
        o.digest(a.quality.read_bytes()) == current["manifest"]["checkpoints"]["quality"],
        "changed estimator",
    )
    check(not a.output.exists(), "choose a fresh output")
    o.write(a.output, replay(current, read(a.previous), read(a.quality)))
