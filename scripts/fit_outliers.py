"""Aggregate field diagnostics from stored scan-frame rows. Never rerun inference.

Rejection and fit errors are observable from the historical transaction. An
accepted miss is consistent with a wrong minimum, weak evidence or a convention
ambiguity. The archived rows cannot reliably separate those causal explanations.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from formacad.data import camera
from formacad.eval import scan_frame
from formacad.kernel import deadline
from formacad.kernel.axial_program import require
from formacad.solvers import local_search
from scripts import check_readability as common

FIELDS = (
    "yaw.angle",
    "polygon.width",
    "countersink.shoulder",
    "counterbore.shoulder",
    "box.length",
    "slot.x",
    "revolve.height",
)


def category(info, raw, fitted):
    if info.get("fit_error") and raw == fitted:
        return "fit_error"
    if raw == fitted:
        return "rejected_or_unchanged"
    return "accepted_miss"


def record(counts, truth, raw, info):
    fitted = info["continuous"]
    diff = scan_frame.errors(truth, fitted)
    if diff is None:
        return
    original = scan_frame.errors(truth, raw)
    if original is None:
        return
    turned = truth[0][0] in ("cylinder", "revolve")
    for field in FIELDS:
        values = counts.setdefault(field, Counter())
        for old, new in zip(original.get(field, ()), diff.get(field, ()), strict=True):
            values["n"] += 1
            values["before"] += int(old > 1)
            values["lost"] += int(old <= 1 < new)
            values["gained"] += int(old > 1 >= new)
            if new <= 1:
                continue
            values["miss"] += 1
            values[category(info, raw, fitted)] += 1
            if np.isclose(old, new, rtol=0, atol=1e-8):
                values["unchanged_error"] += 1
            if len(diff[field]) > 1:
                # The two minimum-cost assignments may differ for repeated
                # tools. Do not infer the motion of a particular physical tool.
                values["multiple_instances"] += 1
            if raw != fitted and old <= 1 < new:
                values["worsened_by_accepted_edit"] += 1
            if field == "yaw.angle" and any(
                (code[-2][0] == "yaw") != (scan_frame.canonical(code)[-2][0] == "yaw")
                for code in (truth, raw, fitted)
            ):
                values["yaw_eliminated_by_convention"] += 1
            if field == "yaw.angle" and turned:
                values["axially_symmetric_stock"] += 1
            if old > 5:
                values["start_beyond_four_plus_tolerance"] += 1


def span_record(stats, truth, raw, spans):
    """Compare scan-axis spans to the intrinsic dimensions supervised as pointers."""
    op = truth[0][0]
    axis = {"polygon": 0, "box": 1, "revolve": 2}.get(op)
    if axis is None:
        return
    require(raw[0][0] == op, "expected matched stock")
    # In all three rows the relevant length occupies index two: polygon
    # circumdiameter, box length or revolved stock height respectively.
    measured = float(spans[axis])
    stats.setdefault(op, Counter()).update(
        n=1,
        same=int(abs(raw[0][2] - measured) < 0.0001),
        span_off=int(abs(measured - truth[0][2]) > 1),
    )


def spans(root):
    seal = common.read_unique(root / "test.json")
    scores = root / "scores/AR-96000-2400000-5801"
    result = {}
    for i in range(2000):
        name = f"test-{i:04d}"
        path = root / "panel" / (name + ".npz")
        row = common.read_unique(scores / (name + ".json"))
        require(common.digest(path) == row["sha"] == seal[name], "changed capture")
        if not row["continuous"].get("exact"):
            continue
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            obs = {key: data[key] for key in camera.CAMERA_FIELDS}
        require(camera.camera_digest(obs) == meta["camera"] == row["camera"], "changed observation")
        span_record(result, meta["truth"], row["draft"]["code"], camera.measure(obs)[0])
    return result


def archive(root):
    seal = common.read_unique(root / "test.json")
    scores = root / "scores/AR-96000-2400000-5801"
    fields = {}
    counts = Counter()
    for i in range(2000):
        name = f"test-{i:04d}"
        path = root / "panel" / (name + ".npz")
        row = common.read_unique(scores / (name + ".json"))
        require(common.digest(path) == row["sha"] == seal[name], "changed capture")
        raw = row["draft"]["code"]
        if not row["raw"].get("executable"):
            common.cool()
            try:
                fixed, reason, repair = deadline.bounded(90, local_search.repair, raw)
                counts[reason or "rebuild succeeded"] += 1
                counts["mechanically_repaired"] += int(fixed is not None and repair is not None)
                counts["cut_removed"] += int(bool(repair and repair["removed"]))
            except (TimeoutError, RuntimeError):
                counts["worker_failure"] += 1
            continue
        if row["continuous"].get("exact"):
            with np.load(path, allow_pickle=False) as data:
                truth = json.loads(str(data["metadata"]))["truth"]
            record(fields, truth, raw, row["fit"])
    return dict(n=2000, fields=fields, raw_failures=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--spans", action="store_true", help="verify the stock pointer convention separately"
    )
    args = parser.parse_args()
    print(json.dumps((spans if args.spans else archive)(args.archive), sort_keys=True))
