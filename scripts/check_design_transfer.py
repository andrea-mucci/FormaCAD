"""Aggregate design-neighbour audit or read-only Gen-64 CPU replay.

Use "near" for geometry parameter comparisons and "replay ROOT" for the first
ten ordinary captures per frozen T1 checkpoint. Neither command writes study
records, changes a claim, starts a fit or sends anything off the local machine.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from scipy.spatial import cKDTree

from formacad.data import design_requests, private_io
from formacad.data.design_schema import Program
from formacad.eval import design_cases
from formacad.kernel.axial_program import require
from scripts import check_readability as common


def _parts(program: Program):
    """Fixed operation choices and variable lengths, omitting fit tolerances."""
    v = program.values
    if "plate" in program.ops:
        # Count a 90 degree rotation as the same plate.
        sides = sorted((v["length"], v["width"]))
        spans = [v[k] for k in ("thickness", "bore", "inset", "diameter", "depth") if k in v]
        yield program.ops, (*sides, *spans)
    elif "ring" in program.ops:
        yield ("ring",), (v["diameter"], v["bore"], v["height"])
        inner = v["diameter"] + v["clearance"]
        yield ("seat",), (inner, inner + 2 * v["wall"], v["height"])
    else:
        ops = tuple(op for op in program.ops if op != "saucer")
        discrete = tuple(v[k] for k in ("ribs", "drains", "twist") if k in v)
        yield (
            (*ops, *discrete),
            tuple(v[k] for k in ("diameter", "height", "wall", "floor", "bore") if k in v),
        )
        if "saucer" in program.ops:
            # Envelope includes 2 mm raised relief on either side.
            inner = v["diameter"] + 2 * v["clearance"] + (4 if "spiral" in ops else 0)
            yield ("saucer",), (inner, inner + 2 * v["wall"], v["floor"])


def _records(program):
    # Both generators use at most two decimal places. Integer coordinates
    # preserve comparisons exactly at the 0.10 mm and 0.50 mm boundaries.
    parts = [(key, tuple(round(d * 100) for d in dims)) for key, dims in _parts(program)]
    yield "design", tuple(key for key, _ in parts), tuple(d for _, dims in parts for d in dims)
    for key, dims in parts:
        yield key[0], key, dims


def neighbours(training, evaluation):
    """Nearest geometry by maximum absolute corresponding length difference."""
    buckets = defaultdict(list)
    totals = defaultdict(Counter)
    for program in training:
        for unit, key, dims in _records(program):
            buckets[key].append(dims)
            totals[unit]["train"] += 1
    trees = {key: cKDTree(rows) for key, rows in buckets.items()}
    for program in evaluation:
        for unit, key, dims in _records(program):
            counts = totals[unit]
            counts["eval"] += 1
            if key not in trees:
                counts["no_matching_ops_counts_twist"] += 1
                continue
            distance, _ = trees[key].query(dims, p=float("inf"))
            for cutoff in (0, 10, 50, 100):
                counts[f"within_{cutoff}_hundredths_mm"] += int(distance <= cutoff)
    return dict(totals)


def _targets(items):
    for i, item in enumerate(items):
        if i % 500 == 0:
            common.cool()
        if item.target is not None:
            yield item.target


def near():
    train = (design_requests.example(i) for i in range(design_requests.TRAIN_SIZE))
    evaluation = (
        design_cases.case(split, i) for split, n in design_cases.SIZES.items() for i in range(n)
    )
    return neighbours(_targets(train), _targets(evaluation))


def compare(counts, stored, current):
    """Compare decoded scalar values only when all operation kinds agree."""
    from formacad.kernel.program import SPEC

    counts["decoded_exact"] += stored == current
    if [r[0] for r in stored] != [r[0] for r in current]:
        return
    counts["operation_sequence_exact"] += 1
    same_structure = True
    largest_mm = 0.0
    for a, b in zip(stored, current, strict=True):
        for name, x, y in zip(SPEC[a[0]], a[1:], b[1:], strict=True):
            if name in ("face", "count"):
                same_structure &= x == y
                continue
            unit = "deg" if name == "angle" else "mm"
            delta = abs(x - y)
            counts["fields_" + unit] += 1
            counts["max_" + unit] = max(counts["max_" + unit], delta)
            if unit == "mm":
                largest_mm = max(largest_mm, delta)
                if delta > 0.01:
                    counts[f"{a[0]}_{name}_gt_0.01_mm"] += 1
    counts["structure_exact"] += same_structure
    counts["structure_and_within_0.01_mm"] += same_structure and largest_mm <= 0.01
    counts["structure_and_within_0.001_mm"] += same_structure and largest_mm <= 0.001


def replay(root):
    """Replay stored scans for regression checks only. No grades against targets."""
    import torch

    from formacad.models import detail
    from formacad.solvers import precision
    from scripts import aperture_predict as raw, check_detail, detail_panel
    from scripts import selective_panel as panel, selective_study as study

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    counts = Counter()
    training_digest = check_detail.train_digest(root, 192000)
    require(
        common.read_unique(root / "selection.json")["training"] == training_digest,
        "changed training release",
    )
    for label in study.LABELS:
        common.cool()
        folder = root / "predictions" / label
        receipt = common.read_unique(folder / "test.receipt")
        files, proof = raw.authorize(root, "test", label, receipt["device"], protocol=panel)
        require(
            receipt == dict(**proof, label=label, split="test", panel=detail_panel.binding(files)),
            "changed prediction receipt",
        )
        checkpoint = root / "models" / (label + ".pt")
        model = raw.load_model(checkpoint, label, "cpu", training_digest=training_digest)
        require(common.digest(checkpoint) == receipt["weights"], "changed checkpoint")
        counts["models"] += 1
        names = (detail_panel.key("test", i) for i in range(10))
        scans = {name: files[name] for name in names}
        for key, row in zip(scans, raw.full_rows(folder, scans, proof), strict=True):
            common.cool()
            counts["attempts"] += 1
            meta, obs, _ = detail_panel.read(root, key, scans[key])
            require(meta["panel"] == "test", "wrong panel")
            stored = row["raw"]
            require(
                stored and stored == precision.decode(row["passes"][-1]), "invalid stored draft"
            )
            try:
                passes, proposals = detail.predict_with_proposals(model, obs)
                current = precision.decode(passes[-1])
            except (ValueError, RuntimeError, OverflowError):
                counts["failures"] += 1
                continue
            counts["proposals_exact"] += proposals == row["proposals"]
            counts["passes_exact"] += passes == row["passes"]
            compare(counts, stored, current)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("near")
    commands.add_parser("replay").add_argument("root", type=Path)
    args = parser.parse_args()
    private_io.disable_crash_dumps()
    try:
        result = near() if args.action == "near" else replay(args.root)
    except Exception:
        parser.exit(1, "Transfer check failed. Verify the local study and sources.\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
