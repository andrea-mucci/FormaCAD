"""Independent geometric stress controls for the six-view deterministic stock route.

Reimplement the published class descriptions. Original auditor solids and random
streams were not supplied. Run unchanged with PYTHONPATH set to either checkout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from unittest.mock import patch

import cadquery as cq
import numpy as np

from formacad.data import camera, private_io, sensor
from formacad.eval import hidden_features, mixed_review
from formacad.kernel.axial_program import require
from formacad.solvers import stock_family

FIRST = (
    "top chamfer",
    "tapered cylinder",
    "underside pocket",
    "square pocket",
    "yaw 2",
    "vertical fillets",
    "hexagon",
    "keyway",
    "cross hole 6",
    "yaw 5",
    "yaw 10",
    "offset bore",
    "countersink",
    "drill point",
    "chamfered pedestal",
    "three tiers",
    "flat shaft",
    "side step",
)
SECOND = (
    "side hole 4",
    "step fillet",
    "draft",
    "top fillet",
    "bottom chamfer",
    "shallow recess",
    "rear counterbore",
    "crown",
    "tilted top",
    "ellipse",
    "mouth chamfer",
    "boss",
    "obround",
    "octagon",
    "groove",
    "tapered bore",
    "split ring",
    "eccentric pedestal",
    "square tier",
    "pedestal bore",
)
EXTRA = tuple(f"extra blind {diameter}" for diameter in (3, 4, 6, 8))
NOISE = (0.1, 0.3, 0.5)
CHANGES = (
    ("depth_sigma_mm", 0.15),
    ("depth_sigma_mm", 0.2),
    ("ray_dropout", 0.1),
    ("ray_dropout", 0.15),
    ("rotation_deg", 1.0),
    ("rotation_deg", 1.5),
    ("translation_mm", 1.0),
)


def sample(kind, index):
    """One-piece reference solids. Every mutation is evaluation-only."""
    seed = 5570000 + 100 * (FIRST + SECOND + EXTRA).index(kind) + index
    rng = np.random.default_rng(seed)
    width, length, height = rng.uniform([64, 54, 29], [88, 72, 44])
    radius = width / 2
    bore = rng.uniform(7, 11)
    top = height / 2
    bottom = -top
    origin = rng.uniform(-20, 20, 3).tolist()

    def plane(z, x=0, y=0):
        return cq.Workplane("XY", origin=(x, y, z))

    def disk(r, z=bottom - 1, h=height + 2, x=0, y=0):
        return plane(z, x, y).circle(r).extrude(h)

    def block(w, length, z, h, x=0, y=0):
        return plane(z, x, y).rect(w, length).extrude(h)

    def cone(a, b, z, h):
        return cq.Solid.makeCone(a, b, h, (0, 0, z))

    box = cq.Workplane("XY").box(width, length, height)
    tool = disk(bore)
    # Most controls retain a central through hole, so a missing main bore
    # cannot by itself explain successful refusal.
    part = box
    target = None
    if kind in {
        "chamfered pedestal",
        "three tiers",
        "step fillet",
        "eccentric pedestal",
        "square tier",
        "pedestal bore",
    }:
        lower = disk(radius, bottom, top)
        upper = disk(radius / 2, 0, top, 4 if kind == "eccentric pedestal" else 0)
        if kind == "square tier":
            upper = block(radius, radius, 0, top)
        if kind == "three tiers":
            upper = disk(radius / 2, 0, top / 2).union(disk(radius / 3, top / 2, top / 2))
        part = lower.union(upper)
        if kind == "chamfered pedestal":
            part = part.edges(">Z").chamfer(3)
        elif kind == "step fillet":
            part = (
                part.edges("%Circle")
                .filter(
                    lambda edge: (
                        abs(edge.Center().z) < 1e-6 and abs(edge.radius() - radius / 2) < 1e-6
                    )
                )
                .fillet(3)
            )
        elif kind == "pedestal bore":
            part = part.cut(disk(2))
        tool = None
    elif kind in EXTRA:
        diameter = float(kind.split()[-1])
        part = part.cut(disk(diameter / 2, top - 9, 10, 21))
        target = dict(
            solid="box",
            center=origin,
            width=float(width),
            length=float(length),
            height=float(height),
            groups={
                "main": dict(
                    diameter=2 * bore, depth="through", counterbore=None, offsets=[[0, 0]]
                ),
                "extra": dict(diameter=diameter, depth=9, counterbore=None, offsets=[[21, 0]]),
            },
        )
    elif kind == "top chamfer":
        part = box.edges(">Z").chamfer(3)
    elif kind == "tapered cylinder":
        part = plane(bottom).circle(radius).extrude(height, taper=3)
    elif kind == "underside pocket":
        part = box.cut(block(11, 13, bottom - 1, 10, 21))
    elif kind == "square pocket":
        tool = block(2 * bore, 2 * bore, top - 10, 11)
    elif kind.startswith("yaw "):
        part = box.rotate((0, 0, 0), (0, 0, 1), float(kind.split()[-1]))
    elif kind == "vertical fillets":
        part = box.edges("|Z").fillet(8)
    elif kind in {"hexagon", "octagon"}:
        part = plane(bottom).polygon(6 if kind == "hexagon" else 8, width).extrude(height)
    elif kind == "keyway":
        part = disk(radius, bottom, height).cut(block(10, 5, bottom - 1, height + 2, bore))
    elif kind in {"cross hole 6", "side hole 4"}:
        r = 3 if kind == "cross hole 6" else 2
        part = box.cut(cq.Workplane("YZ", origin=(-radius - 1, 18, 0)).circle(r).extrude(width + 2))
    elif kind == "offset bore":
        tool = disk(bore, x=3)
    elif kind in {"countersink", "mouth chamfer"}:
        delta = 6 if kind == "countersink" else 2
        part = box.cut(cone(bore, bore + delta, top - delta, delta))
    elif kind == "drill point":
        tool = disk(bore, 0, top + 1).union(cone(0, bore, -0.6 * bore, 0.6 * bore))
    elif kind == "flat shaft":
        part = disk(radius, bottom, height).cut(block(12, width, bottom - 1, height + 2, radius))
    elif kind == "side step":
        part = box.cut(block(14, length + 2, 0, top + 1, radius))
    elif kind == "draft":
        part = plane(bottom).rect(width, length).extrude(height, taper=2)
    elif kind == "top fillet":
        part = box.edges(">Z").fillet(3)
    elif kind == "bottom chamfer":
        part = box.edges("<Z").chamfer(3)
    elif kind == "shallow recess":
        part = box.cut(block(8, 8, top - 0.6, 1, 21))
    elif kind == "rear counterbore":
        part = box.cut(disk(bore + 6, bottom - 1, 1 + rng.uniform(5, 14)))
    elif kind == "crown":
        # Revolve a shallow circular arc. Avoid clipping the crown at the bore.
        part = (
            cq.Workplane("XZ")
            .moveTo(0, bottom)
            .lineTo(radius, bottom)
            .lineTo(radius, top)
            .threePointArc((radius / 2, top + 0.6), (0, top + 0.8))
            .close()
            .revolve()
        )
    elif kind == "tilted top":
        part = box.cut(
            block(width + 10, length + 10, top - 1, 10).rotate((0, 0, top - 1), (0, 1, top - 1), 1)
        )
    elif kind == "ellipse":
        tool = plane(bottom - 1).ellipse(bore * 1.2, bore).extrude(height + 2)
    elif kind == "boss":
        part = box.union(disk(5, top, 1.5, 21))
    elif kind == "obround":
        part = plane(bottom).slot2D(width, width * 0.62).extrude(height)
    elif kind == "groove":
        part = box.cut(block(width + 2, 5, top - 4, 5, y=19))
    elif kind == "tapered bore":
        tool = cone(bore, bore + (height + 2) * np.tan(np.deg2rad(5)), bottom - 1, height + 2)
    elif kind == "split ring":
        part = disk(radius, bottom, height).cut(
            block(radius + 1, 4, bottom - 1, height + 2, radius / 2)
        )
    else:
        raise ValueError("unknown control")
    if tool is not None:
        part = part.cut(tool)
    shape = part.val().translate(tuple(origin))
    require(shape.isValid() and len(shape.Solids()) == 1, "invalid challenge")
    return shape, target, seed


def score(target, obs):
    row = dict(camera=camera.camera_digest(obs), accepted=False, correct=False)
    try:
        result = stock_family.reconstruct(obs)[0]
    except ValueError:
        return row
    row["accepted"] = True
    error = mixed_review.errors(target, result) if target is not None else None
    row["correct"] = bool(error and max(error.values()) <= 1)
    return row


def trial(job):
    panel, kind, index = job
    runs = {}
    settings = [("depth_sigma_mm", value) for value in NOISE]
    if panel in (1, 2):
        shape, target, seed = sample(kind, index)
    else:
        settings += list(CHANGES)
    for name, value in settings:
        with patch.dict(sensor.SETTINGS, {name: value}):
            if panel in (1, 2):
                obs = hidden_features.observe(shape, seed + 10000)
            else:
                target, obs, _ = mixed_review.example(kind, index, 5590000 + panel * 10000)
        runs[f"{name}={value}"] = score(target, obs)
    return dict(panel=panel, kind=kind, index=index, runs=runs)


def jobs(count):
    for panel, names in enumerate(
        (FIRST + EXTRA, SECOND, ("single", "pedestal"), ("single", "compound", "pedestal")), 1
    ):
        for kind in names:
            for index in range(count):
                yield panel, kind, index


def summarize(rows, count):
    require(
        [(r["panel"], r["kind"], r["index"]) for r in rows] == list(jobs(count)), "missing controls"
    )
    groups = {}
    for row in rows:
        tag = row["kind"] if row["panel"] <= 2 else f"supported {row['panel'] - 2}"
        for setting, scores in row["runs"].items():
            cell = groups.setdefault(tag, {}).setdefault(setting, dict(n=0, accepted=0, correct=0))
            cell["n"] += 1
            for key in ("accepted", "correct"):
                cell[key] += scores[key]
    for group in groups.values():
        for cell in group.values():
            cell["wrong"] = cell["accepted"] - cell["correct"]
            cell["wrong_interval"] = mixed_review.interval(cell["wrong"], cell["n"])
    return groups


def paired(old, new):
    """Recompute both summaries and require identical paired captures before reporting."""
    records = [private_io.read_unique(root / "evidence.json") for root in (old, new)]
    summaries = [summarize(rows, 32) for rows in records]
    for root, summary in zip((old, new), summaries, strict=True):
        require(summary == private_io.read_unique(root / "summary.json"), "changed summary")
    for a, b in zip(*records, strict=True):
        require(a["runs"].keys() == b["runs"].keys(), "changed settings")
        for key in a["runs"]:
            require(a["runs"][key]["camera"] == b["runs"][key]["camera"], "unpaired captures")
    return summaries


def report(old, new):
    previous, current = paired(old, new)
    print("### Unsupported controls and extra openings")
    print()
    print(
        "Each line gives the old and revised rule counts on identical captures at 0.10, 0.30 and 0.50 mm depth noise, in that order. Each cell reads old accepted → revised accepted, followed by revised wrong proposals / 32 attempts and their two-sided 95% Wilson interval in percent. Every returned program on the 38 unsupported classes is a false proposal. An extra blind hole can be represented by compound stock, so that control counts a return as correct only when all features and dimensions match within 1 mm. Refusals never count as successes. The intervals describe these simulated draws separately, with no multiplicity adjustment."
    )
    for title, names in (("Round one", FIRST), ("Round two", SECOND), ("Extra blind holes", EXTRA)):
        print(f"\n**{title}**\n")
        for kind in names:
            cells = []
            for sigma in NOISE:
                key = f"depth_sigma_mm={sigma}"
                prior = previous[kind][key]
                cell = current[kind][key]
                low, high = cell["wrong_interval"]
                cells.append(
                    f"{prior['accepted']} → {cell['accepted']}, {cell['wrong']}/32 [{100 * low:.1f}, {100 * high:.1f}]"
                )
            print(f"- {kind.capitalize()} — " + " · ".join(cells))
        totals = []
        for sigma in NOISE:
            key = f"depth_sigma_mm={sigma}"
            counts = [
                sum(summary[kind][key]["wrong"] for kind in names)
                for summary in (previous, current)
            ]
            totals.append(f"{counts[0]} → {counts[1]} of {32 * len(names)}")
        print(
            "\nWrong proposals across this selected panel were "
            + ", ".join(totals)
            + " respectively."
        )
    print("\n### One-factor sensor changes")
    print(
        "\nThese after-solver checks change one sensor setting at a time, holding the other historical settings fixed. Each line gives the 64-design and 96-design panels respectively. Each cell reads old accepted → revised accepted, followed by revised correct / attempted. Correct requires exact stock and cut structure and every source dimension including placement within 1 mm. A refusal fails. There is no edit or export credit.\n"
    )
    for key in current["supported 1"]:
        cells = []
        for kind in ("supported 1", "supported 2"):
            prior = previous[kind][key]
            cell = current[kind][key]
            cells.append(f"{prior['accepted']} → {cell['accepted']}, {cell['correct']}/{cell['n']}")
        print("- " + key.replace("_", " ").replace("=", " ") + " — " + " · ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--compare", type=Path, help="print paired aggregate review against a prior run"
    )
    args = parser.parse_args()
    if args.compare:
        return report(args.compare, args.output)
    os.umask(0o077)
    if not args.verify:
        private_io.private_output(args.output)
    count = 1 if args.smoke else 32
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trial, jobs(count)))
    summary = summarize(rows, count)
    private_io.study_results(args.output, rows, summary, verify=args.verify)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
