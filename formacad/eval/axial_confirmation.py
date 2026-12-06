"""One fixed paired confirmation of the visible-only training intervention."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cadquery as cq
import numpy as np
import torch

from formacad.data import axial_examples as data, visible_samples
from formacad.eval import axial as study, report
from formacad.eval.axial_report import LABELS
from formacad.eval.baselines import RUNGS
from formacad.eval.bench_v1 import sensor
from formacad.kernel import axial_program as kernel
from formacad.kernel.section_loft import tessellate
from formacad.models import axial, train_axial
from formacad.solvers import axial_fit

COUNT = 64
FINGERPRINT = "0f96995bc802a9c3d5dfca5c40e8d38e384014827086f04242e46517df24af78"
SEEDS = (4401, 4402)


def programs():
    # Stratify each continuous variable independently. Use quarter-mm stock dimensions.
    rng = np.random.default_rng(441007)
    cube = np.column_stack([(rng.permutation(COUNT) + 0.5) / COUNT for _ in range(8)])
    classes = rng.permutation(np.arange(COUNT) % 4)
    for row, label in zip(cube, classes, strict=True):
        width, length, height = (
            np.round((np.array([38, 38, 16]) + row[:3] * [67, 67, 62]) * 4) / 4
        ).tolist()
        solid = "cylinder" if label >= 2 else "box"
        if solid == "cylinder":
            length = width
        through = bool(label % 2)
        yield dict(
            solid=solid,
            through=through,
            width=width,
            length=length,
            height=height,
            diameter=float(round(min(width, length) * (0.17 + 0.45 * row[3]), 2)),
            depth=height if through else float(round(height * (0.2 + 0.62 * row[4]), 2)),
            center=((row[5:] - 0.5) * 48).tolist(),
        )


def reference(program):
    # Separate construction path using a sketched extrusion and a top-face hole.
    wp = cq.Workplane("XY")
    profile = (
        wp.circle(program["width"] / 2)
        if program["solid"] == "cylinder"
        else wp.rect(program["width"], program["length"])
    )
    blank = profile.extrude(program["height"])
    part = (
        blank.faces(">Z")
        .workplane()
        .hole(program["diameter"], depth=None if program["through"] else program["depth"])
    )
    x, y, z = program["center"]
    shape = part.val().translate((x, y, z - program["height"] / 2))
    kernel.check_shape(program, shape)
    return shape


def registry():
    specs = list(programs())
    seen = {
        data.identity(data.recipe(split, i)) for split, n in data.COUNTS.items() for i in range(n)
    }
    for spec in specs:
        key = data.identity(spec)
        if key in seen:
            raise ValueError("confirmation collision")
        seen.add(key)
    if digest(specs) != FINGERPRINT:
        raise ValueError("changed confirmation specifications")
    return specs


def digest(specs):
    return hashlib.sha256(json.dumps(specs, sort_keys=True).encode()).hexdigest()


def compare(cases):
    if len(cases) != COUNT or any(
        len(pair) != 4 or any(set(row) != set(RUNGS) for row in pair) for pair in cases
    ):
        raise ValueError("incomplete confirmation")
    arms = {}
    for name, start in (("original", 0), ("visible", 2)):
        pairs = [pair[start : start + 2] for pair in cases]
        # No validation cutoff or unsupported challenge is estimated on confirmation.
        base = study.summary(pairs, [], [{k: None for k in RUNGS}] * 2)
        arms[name] = {
            k: {
                field: r[field]
                for field in (
                    "attempts",
                    "measured",
                    "operations",
                    "topology",
                    "passed",
                    "mae",
                    "minus_box",
                    "risk_curve",
                )
            }
            for k, r in base["rungs"].items()
        }
    rng = np.random.default_rng(441008)
    indices = rng.integers(COUNT, size=(5000, COUNT))
    paired = {}
    for key in ("network", "network_solver"):
        paired[key] = {}
        for metric in ("passed", "operations"):
            scores = np.array(
                [[int(bool(r[key] and r[key][metric])) for r in pair] for pair in cases]
            )
            delta = scores[:, 2:].mean(1) - scores[:, :2].mean(1)
            paired[key][metric] = [
                float(delta.mean()),
                *np.quantile(delta[indices].mean(1), [0.025, 0.975]).tolist(),
            ]
    return dict(arms=arms, visible_minus_original=paired)


def render(result):
    sections = []
    for name, rows in result["arms"].items():
        sections.append("### " + name.capitalize() + " training")
        sections.append(
            report.table(
                rows,
                [
                    "Measured",
                    "Genus",
                    "Both operations",
                    "Joint pass",
                    "Height MAE",
                    "Diameter MAE",
                    "Depth MAE",
                    "Δ diameter vs b",
                ],
                lambda r: [
                    *[
                        report.counts(r[k], r["attempts"])
                        for k in ("measured", "topology", "operations", "passed")
                    ],
                    *[report.number(r["mae"][j] if r["mae"] else None) for j in (2, 3, 4)],
                    report.number(r["minus_box"][3] if r["minus_box"] else None),
                ],
                labels=LABELS,
            )
        )
    return "\n\n".join(sections)


def envelope_diagnostic(cases):
    """Upper bounds with the decoded stock spans and pose held fixed."""
    lines = []
    for label, start in (("Original", 0), ("Visible", 2)):
        rows = [r["network"] for pair in cases for r in pair[start : start + 2]]
        errors = np.asarray([r["errors"] for r in rows if r], float).reshape(-1, 8)
        within = errors <= study.LIMIT
        stock = int(within[:, [0, 1, 2, 5, 6, 7]].all(1).sum())
        cut = int(within[:, 3:5].all(1).sum())
        lines.append(
            f"{label} training, raw network with measured envelope. Stock spans and placement within tolerance on {stock}/{len(rows)}. Both cut dimensions within tolerance on {cut}/{len(rows)}."
        )
    return "\n\n".join(lines)


def run(root, original, visible, output):
    train_axial.private_output(output)
    stamp = train_axial.fingerprint(root)
    nets = []
    hashes = []
    for mode, folder in enumerate((original, visible)):
        for seed in SEEDS:
            path = folder / f"{seed}.pt"
            meta = torch.load(path, map_location="cpu", weights_only=True)
            if (
                meta["seed"] != seed
                or meta["epochs"] != 60
                or meta["training_sha256"] != stamp
                or meta.get("rays_only", False) is not bool(mode)
            ):
                raise ValueError("unmatched checkpoint")
            hashes.append(data.digest(path))
            nets.append(axial.load(path))
    controls = axial_fit.Controls(
        [data.load(root, "train", i) for i in range(data.COUNTS["train"])]
    )
    specs = registry()
    cases = []
    for i, truth in enumerate(specs):
        rays = sensor.observe(tessellate(reference(truth)), 44110000 + i)
        obs = visible_samples.from_rays(rays, [4408, i])
        cases.append(study.case(controls, nets, obs, truth))
    result = compare(cases)
    evidence = dict(private=True, training=stamp, weights=hashes, specs=digest(specs), cases=cases)
    for name, value in (("summary", result), ("evidence", evidence)):
        (output / f"{name}.json").write_text(json.dumps(value, allow_nan=False, indent=2))
    return render(result) + "\n\n" + envelope_diagnostic(evidence["cases"])


def verify(root, original, visible, output):
    evidence = json.loads((output / "evidence.json").read_text())
    hashes = [
        data.digest(folder / f"{seed}.pt") for folder in (original, visible) for seed in SEEDS
    ]
    if (
        evidence["private"] is not True
        or evidence["training"] != train_axial.fingerprint(root)
        or evidence["weights"] != hashes
        or evidence["specs"] != digest(registry())
    ):
        raise ValueError("changed confirmation inputs")
    for pair in evidence["cases"]:
        if any(row[k] != pair[0][k] for row in pair for k in RUNGS[:4]):
            raise ValueError("unpaired controls")
    result = compare(evidence["cases"])
    if result != json.loads((output / "summary.json").read_text()):
        raise ValueError("changed confirmation results")
    return render(result) + "\n\n" + envelope_diagnostic(evidence["cases"])


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "original", "visible", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = vars(parser.parse_args())
    action = verify if args.pop("verify") else run
    print(action(**args))
