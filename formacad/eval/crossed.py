"""Frozen six-rung comparison with shape family crossed against acquisition quality."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

from formacad.data import fluted
from formacad.data.mesh_io import depth_views
from formacad.eval import baselines, report
from formacad.eval.bench_v1 import evaluate, families, sensor
from formacad.kernel import channel_step, section_loft

VERSION = "crossed_v1"
BLOCKS = 6
FAMILIES = ("fluted", *families.FAMILIES)
CONDITIONS = ("clean", "perturbed")
SEED = 440501


def cases():
    """Public fixed prefixes. All four families have the same nominal base registration."""
    if families.fingerprint() != families.FINGERPRINT:
        raise ValueError("changed independent family specifications")
    independent = list(families.cases())
    for block in range(BLOCKS):
        yield block, "fluted", fluted.design(baselines.TEST[block])
        for family in families.FAMILIES:
            case = [r for r in independent if r["family"] == family][block]
            yield block, family, dict(case, base=0.0)


def paired_observations(triangles, block):
    """Reuse surface draws, camera frame and pitch. No pose correction at inference."""
    rng = np.random.default_rng([SEED, block])
    rotation, offset = sensor.pose(rng)
    tri = np.asarray(triangles, float)
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("invalid reference tessellation")
    index = rng.choice(len(tri), sensor.SETTINGS["point_count"], p=area / area.sum())
    weights = rng.dirichlet(np.ones(3), size=len(index))
    points = (weights[:, :, None] * tri[index]).sum(1)
    normals = sensor.unit(cross[index])
    lo, hi = tri.min((0, 1)), tri.max((0, 1))
    center = 5 * np.round((lo + hi) / 10)
    extent = 5 * np.ceil((np.max(hi - lo) + 12) / 5)
    camera = dict(center_mm=center, extent_mm=[extent] * 3)

    def view(surface, xyz, directions, noisy):
        depth, mask, pitch = depth_views(surface, camera)
        if noisy:
            depth, mask = sensor.disturb_rays(depth, mask, rng)
        else:
            depth = np.where(mask, depth, 0.0)
        return dict(
            points_mm=xyz,
            normals=directions,
            depth_mm=depth,
            mask=mask,
            center_mm=center.copy(),
            pitch_mm=np.array(pitch),
        )

    return dict(
        clean=view(tri, points, normals, False),
        perturbed=view(
            tri @ rotation.T + offset,
            points @ rotation.T + offset,
            sensor.perturb(normals @ rotation.T, rng),
            True,
        ),
    )


def one(job):
    case, baseline, weights, legacy = job
    if legacy is not True:
        raise ValueError("explicit historical opt-in required")
    block, family, params = case
    shape = channel_step.build(params) if family == "fluted" else families.build(params)
    reference = evaluate.measure(shape)
    triangles = section_loft.tessellate(shape)
    paired = {}
    for condition, obs in paired_observations(triangles, block).items():
        guesses = evaluate.estimates(baseline, obs, weights, legacy)
        row = {}
        for rung, recipe in guesses.items():
            try:
                row[rung] = evaluate.score(reference, triangles, obs, recipe)
            except (ValueError, RuntimeError, ArithmeticError):
                # Failed candidates stay in the denominator. Reference failures abort.
                continue
        paired[condition] = row
    return block, family, paired


def effects(grid):
    """Match sensor changes within solid. Resample whole four-family blocks."""
    samples = np.random.default_rng(SEED).integers(BLOCKS, size=(5000, BLOCKS))

    def estimate(x):
        lo, hi = np.quantile(x[samples].mean(1), [0.025, 0.975])
        return dict(mean=float(x.mean()), low=float(lo), high=float(hi))

    out = {}
    for rung in baselines.RUNGS:
        out[rung] = {}
        for metric in ("topology", "layout", "passed"):
            values = np.array(
                [
                    [
                        [grid[b, f][c].get(rung, {}).get(metric, False) for c in CONDITIONS]
                        for f in FAMILIES
                    ]
                    for b in range(BLOCKS)
                ],
                float,
            )
            inside = values[:, 0, :]
            outside = values[:, 1:, :].mean(1)
            a = inside[:, 1] - inside[:, 0]
            b = outside[:, 1] - outside[:, 0]
            out[rung][metric] = dict(
                fluted_sensor=estimate(a),
                independent_sensor=estimate(b),
                clean_family_gap=estimate(outside[:, 0] - inside[:, 0]),
                perturbed_family_gap=estimate(outside[:, 1] - inside[:, 1]),
                interaction=estimate(b - a),
            )
    return out


def summarize(rows):
    grid = {(block, family): paired for block, family, paired in rows}
    expected = {(b, f) for b in range(BLOCKS) for f in FAMILIES}
    if (
        len(rows) != len(expected)
        or set(grid) != expected
        or any(set(pair) != set(CONDITIONS) for pair in grid.values())
    ):
        raise ValueError("missing, duplicate or unpaired reference")
    groups = {f: [f] for f in FAMILIES}
    groups["independent"] = families.FAMILIES
    cells = {
        name: {
            c: evaluate.summarize([grid[b, f][c] for b in range(BLOCKS) for f in group], True)
            for c in CONDITIONS
        }
        for name, group in groups.items()
    }
    return dict(
        version=VERSION,
        allow_legacy_priors=True,
        nominal_base_registration_mm=0,
        legacy_features=[
            "near-exact normal tests",
            "registered zero base",
            "family-specific inverse search",
        ],
        supplied_measurements=False,
        step_round_trip=False,
        training=False,
        references=len(grid),
        attempts_per_rung=len(grid) * len(CONDITIONS),
        fits=1,
        perturbed_sensor=sensor.SETTINGS,
        limit_mm=evaluate.LIMIT_MM,
        cells=cells,
        effects=effects(grid),
    )


def run(dataset, weights, output, workers, allow_legacy_priors):
    if allow_legacy_priors is not True or not 1 <= workers <= 4:
        raise ValueError("opt in to historical assumptions and use one to four workers")
    if output.exists() or output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("choose fresh output outside the checkout")
    inputs = (dataset / "manifest.json", weights)
    before = list(map(baselines.digest, inputs))
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("arm"),
        checkpoint.get("seed"),
        checkpoint["hashes"]["dataset"],
        checkpoint.get("training_designs"),
        checkpoint.get("steps"),
    ) != ("feedback", 4201, before[0], 768, 500):
        raise ValueError("wrong frozen feedback study")
    del checkpoint
    baseline = baselines.Baselines(dataset)
    evaluate.load_network.cache_clear()
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(
            pool.map(one, ((case, baseline, weights, allow_legacy_priors) for case in cases()))
        )
    if before != list(map(baselines.digest, inputs)):
        raise ValueError("inputs changed during evaluation")
    result = summarize(rows)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    return result["attempts_per_rung"]


def tables(result):
    """Render only the public aggregate comparisons, keeping all six rows."""
    if result["version"] != VERSION or result["allow_legacy_priors"] is not True:
        raise ValueError("unexpected acquisition protocol")
    parts = []
    for family in ("fluted", "independent"):
        for condition in CONDITIONS:
            rows = result["cells"][family][condition]
            parts.append(f"### {family.capitalize()}, {condition}")

            def values(row):
                total = row["attempts"]
                return [
                    report.counts(row["measured"], total),
                    report.triple(row["measured_mae_mm"]),
                    report.counts(row["matched_box_cases"], total),
                    report.triple(row["minus_box_mae_mm"]),
                    report.counts(row["exact_betti"], total),
                    report.counts(row["matching_caps_and_betti"], total),
                    report.counts(row["within_limit"], total),
                    report.operating(row["risk_coverage"]["passed"])[1],
                ]

            parts.append(
                report.table(
                    rows,
                    [
                        "Measured",
                        "XYZ MAE mm",
                        "Pairs with b",
                        "Δ XYZ MAE mm vs b",
                        "Betti",
                        "Also caps",
                        "Joint",
                        "Coverage / risk ≤50%",
                    ],
                    values,
                )
            )
    for name in ("topology", "passed"):
        parts.append(
            "### Paired effects on "
            + ("Betti agreement" if name == "topology" else "joint success")
        )
        parts.append(
            report.table(
                result["effects"],
                [
                    "Fluted sensor",
                    "Independent sensor",
                    "Clean family gap",
                    "Perturbed family gap",
                    "Interaction",
                ],
                lambda row: [
                    report.interval(row[name][key])
                    for key in (
                        "fluted_sensor",
                        "independent_sensor",
                        "clean_family_gap",
                        "perturbed_family_gap",
                        "interaction",
                    )
                ],
            )
        )
    return "\n\n".join(parts)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--allow-legacy-priors", required=True, action="store_true")
    parser.add_argument(
        "--tables",
        action="store_true",
        help="Print six-row aggregate Markdown tables after scoring",
    )
    args = vars(parser.parse_args())
    show = args.pop("tables")
    try:
        count = run(**args)
        if show:
            print(tables(json.loads(args["output"].read_text())))
            return
    except Exception as exc:
        raise SystemExit("Crossed benchmark incomplete (" + type(exc).__name__ + ").") from None
    print(f"Completed {count} attempts per rung.")


if __name__ == "__main__":
    main()
