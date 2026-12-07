"""Measure end corrections inside whole predicted solids. Emit aggregates only."""

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from formacad.data import fusion_intake, private_io
from formacad.eval import real, section_balance, section_extension
from formacad.eval.real import require
from formacad.models import late_fusion, metric_encoder

METRICS = (
    "section_iou",
    "exact_sections",
    "actual_end_iou",
    "boundary_f1",
    "exact_betti",
    "lost",
    "recovered",
)


def remainder(rows, previous):
    known = {r["key"] for r in previous}
    seen = {r["group"] for r in previous}
    _, counts = real.select(rows)
    candidates, _ = real.select(rows, size=counts["eligible"])
    require(known <= {real.key(row) for _, row in candidates})
    panel = []
    for group, row in candidates:
        source = row["provenance"]
        if real.key(row) in known or source["rights"].get("local_evaluation") != "allow":
            continue
        require(source["intended_use"] == "evaluation_only")
        panel.append(
            dict(
                group=group,
                key=real.key(row),
                root=row["root"],
                source=source,
                in_previous_groups=group in seen,
            )
        )
    return panel


def inputs(bindings):
    bindings = bindings.resolve(strict=True)
    config = private_io.read_unique(bindings)

    def local(value):
        require(isinstance(value, str) and value.strip())
        return (bindings.parent / value).resolve(strict=True)

    return (
        local(config["index_list"]),
        list(map(local, config["training"])),
        local(config["standing"]),
        local(config["extension"]),
        local(config["study"]),
        list(map(local, config["parents"])),
    )


def exposure(rows, prior_keys, groups):
    """Screen entire recorded groups, including aliases and cross-group family exposure."""
    names = real.creator_groups(rows)
    require(prior_keys <= {real.key(row) for row in rows})
    blocked = set()
    historical = set()
    families = {}
    for row in rows:
        aliases = real.creator_keys(row)
        group = real.order(names[aliases[0]]) if aliases else None
        if real.key(row) in prior_keys:
            blocked.update(real.identity(row))
            historical.add(group)
        if group in groups:
            families.setdefault(group, set()).update(real.identity(row))
    require(groups == families.keys())
    overlap = {group for group, identity in families.items() if blocked & identity}
    family = {
        group
        for group, identity in families.items()
        if any(k == "family_id" for k, _ in blocked & identity)
    }
    return dict(
        historical_groups=len(groups & historical),
        family_overlap_without_historical_group=len(family - historical),
        other_overlap=len(overlap - historical - family),
        no_recorded_overlap=len(groups - historical - overlap),
    )


def screen(bindings, cache):
    index, training, standing, extension, study, parents = inputs(bindings)
    selection_data, _ = selection(bindings)
    require(private_io.read_unique(cache / "panel.json") == selection_data)
    previous = real.frozen(standing) + private_io.read_unique(extension / "extension.json")["panel"]
    prior = {r["key"] for r in previous}
    for path in training:
        release = private_io.read_unique(path)
        if "groups" in release:
            prior.update(release["test_meshes"])
        if "releases" in release:
            prior.update(r["key"] for r in release["releases"]["evaluation"]["rows"])
    groups = {r["group"] for r in selection_data["panel"] if not r["in_previous_groups"]}
    return exposure(real.inventory(index)[0], prior, groups)


def selection(bindings):
    index, training, standing, extension, study, parents = inputs(bindings)
    snapshot, extra, grids = section_extension.checked_panel(index, training, standing, extension)
    rows, sources = real.inventory(index)
    panel = remainder(rows, real.frozen(standing) + extra)
    evidence = dict(
        private=True,
        redistribution="deny",
        panel=panel,
        sources=sources,
        standing=real.file_hash(standing / "panel.json"),
        extension=real.file_hash(snapshot),
        study=real.file_hash(study / "evidence.json"),
        summary=real.file_hash(study / "summary.json"),
        parents=list(map(real.file_hash, parents)),
    )
    return evidence, grids


def prepare(bindings, cache, workers):
    require(1 <= workers <= 8)
    private_io.private_output(cache)
    selection_data, _ = selection(bindings)
    real.write(cache / "panel.json", selection_data)
    jobs = [(cache / f"{i}.npz", row) for i, row in enumerate(selection_data["panel"])]
    with ProcessPoolExecutor(workers) as pool:
        hashes = list(pool.map(real.prepare_one, jobs))
    real.write(
        cache / "captures.json",
        dict(private=True, panel=real.file_hash(cache / "panel.json"), hashes=hashes),
    )
    return dict(attempts=len(jobs), prepared=sum(map(bool, hashes)))


def replace_ends(raw, masks):
    """Never overwrite an ambiguous single slice or invent axial support."""
    require(
        raw.dtype == masks.dtype == bool and raw.shape == (32,) * 3 and masks.shape == (2, 32, 32)
    )
    z = np.flatnonzero(raw.any((1, 2)))
    result = raw.copy()
    if len(z) < 2:
        return result, True
    result[z[[0, -1]]] = masks
    return result, False


def surface(grid):
    return grid & ~ndimage.binary_erosion(grid)


def score_view(raw, masks, target):
    ends, boundary, betti = target
    scores = []
    for pair in masks:
        solid, fallback = replace_ends(raw, pair)
        requested = real.measure(pair, ends)
        actual = real.measure(real.ends(solid), ends)
        edge = surface(solid)
        f1 = float(2 * (edge & boundary).sum() / (edge.sum() + boundary.sum()))
        exact = fusion_intake.betti(solid) == betti
        if not scores:
            require(np.array_equal(solid, raw))
            original = exact
        scores.append(
            [
                requested["section_iou"],
                requested["exact_sections"],
                actual["section_iou"],
                f1,
                float(exact),
                float(original and not exact),
                float(exact and not original),
            ]
        )
    return scores, int(fallback)


@torch.inference_mode()
def predict(row, arrays, fields, models):
    truth = arrays["truth"]
    require(truth.dtype == bool and truth.shape == (32,) * 3 and truth.any())
    target = real.ends(truth), surface(truth), fusion_intake.betti(truth)
    views = torch.from_numpy(real.features((row, arrays))[0])
    scores = []
    fallbacks = 0
    for field, heads in zip(fields, models, strict=True):
        logits = field(views)
        require(torch.isfinite(logits).all().item())
        prob = logits.sigmoid()
        planes = late_fusion.evidence(prob)
        masks = [planes[:, :2] >= 0.5, planes[:, :2] >= heads["threshold"]]
        for name in section_balance.ARMS[2:]:
            values = heads[name](planes)
            require(torch.isfinite(values).all().item())
            masks.append(values >= 0)
        conditions = []
        for raw, pairs in zip((prob >= 0.5).numpy(), torch.stack(masks, 1).numpy(), strict=True):
            result, fallback = score_view(raw, pairs, target)
            conditions.append(result)
            fallbacks += fallback
        scores.append(conditions)
    return dict(scores=scores, fallbacks=fallbacks)


def summary(groups, records):
    require(len(groups) == len(records))
    shape = (2, 6, len(section_balance.ARMS), len(METRICS))
    values = np.stack([np.zeros(shape) if "scores" not in r else r["scores"] for r in records])
    require(values.shape == (len(groups), *shape) and np.all((values >= 0) & (values <= 1)))

    def compare(matrix):
        paired = np.concatenate([matrix, matrix[:, 1:] - matrix[:, :1]], 1)
        names = [*section_balance.ARMS, *(arm + "_minus_raw" for arm in section_balance.ARMS[1:])]
        stats = real.bootstrap(groups, paired.reshape(len(groups), -1))
        return {
            arm: {
                metric: real.interval(stats[i * len(METRICS) + j])
                for j, metric in enumerate(METRICS)
            }
            for i, arm in enumerate(names)
        }

    means = values.mean(2)
    return dict(
        attempts=len(groups),
        creators=len(set(groups)),
        missing=sum("scores" not in r for r in records),
        fallbacks=sum(r.get("fallbacks", 0) for r in records),
        paired=compare(means.mean(1)),
        lineages=[compare(m) for m in means.transpose(1, 0, 2, 3)],
    )


def planning(study):
    pilot = private_io.read_unique(study / "evidence.json")["standing"]
    require(len(set(pilot["groups"])) == len(pilot["records"]) == 200)
    scores = np.asarray(pilot["records"])
    sd = float((scores[:, :, 2, :, 0] - scores[:, :, 0, :, 0]).mean((1, 2)).std(ddof=1))
    return dict(
        pilot_groups=200,
        paired_sd=sd,
        margin=0.01,
        alternative=0.02,
        required_new_groups=math.ceil(((1.960 + 0.842) * sd / 0.01) ** 2),
    )


def load_predictors(bindings):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, training, standing, _, study, parents = inputs(bindings)
    models = section_extension.restore(study, parents, training, standing, "cpu")
    fields = [metric_encoder.load(path).field.eval() for path in parents]
    return fields, models


def score_block(job):
    bindings, cache, grids, items = job
    fields, models = load_predictors(bindings)
    results = []
    for i, row, sha in items:
        if sha is None:
            results.append((i, None, dict(failure="preparation")))
            continue
        path = cache / f"{i}.npz"
        require(real.file_hash(path) == sha)
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        grid = real.digest(np.packbits(arrays["truth"]).tobytes())
        if grid in grids:
            results.append((i, None, dict(failure="training_grid")))
            continue
        results.append((i, grid, predict(row, arrays, fields, models)))
    return results


def run(bindings, cache, output, verify=False, workers=1):
    require(1 <= workers <= 8)
    if not verify:
        private_io.private_output(output)
    expected, grids = selection(bindings)
    require(private_io.read_unique(cache / "panel.json") == expected)
    captures = private_io.read_unique(cache / "captures.json")
    require(
        captures["private"] is True and captures["panel"] == real.file_hash(cache / "panel.json")
    )
    study = inputs(bindings)[4]
    panel = expected["panel"]
    items = list(zip(range(len(panel)), panel, captures["hashes"], strict=True))
    jobs = [(bindings, cache, grids, items[i::workers]) for i in range(workers)]
    if workers == 1:
        results = score_block(jobs[0])
    else:
        with ProcessPoolExecutor(workers) as pool:
            results = sorted(item for block in pool.map(score_block, jobs) for item in block)
    require([i for i, _, _ in results] == list(range(len(panel))))
    successful = [grid for _, grid, _ in results if grid is not None]
    repeated = len(successful) - len(set(successful))
    records = [record for _, _, record in results]
    groups = [row["group"] for row in panel]
    report = summary(groups, records)
    report.update(
        planning=planning(study),
        repeated_grids=repeated,
        training_collisions=sum(r.get("failure") == "training_grid" for r in records),
        groups_outside_two_panels=len({r["group"] for r in panel if not r["in_previous_groups"]}),
    )
    evidence = dict(
        private=True,
        redistribution="deny",
        captures=real.file_hash(cache / "captures.json"),
        metrics=METRICS,
        arms=section_balance.ARMS,
        groups=groups,
        records=records,
    )
    private_io.study_results(output, evidence, report, verify=verify)
    return report


def main(argv=None):
    parser = real.Parser(description=__doc__)
    parser.add_argument("bindings", type=Path)
    parser.add_argument("cache", type=Path)
    commands = parser.add_subparsers(required=True, dest="command")
    commands.add_parser("screen")
    commands.add_parser("prepare").add_argument("--workers", type=int, default=1)
    score = commands.add_parser("score")
    score.add_argument("output", type=Path)
    score.add_argument("--verify", action="store_true")
    score.add_argument("--workers", type=int, default=1)
    args = vars(parser.parse_args(argv))
    action = {"prepare": prepare, "score": run, "screen": screen}[args.pop("command")]
    os.umask(0o077)
    try:
        with real.quiet():
            report = action(**args)
        print(json.dumps(report, allow_nan=False))
    except Exception:
        parser.exit(1, "Private whole-solid evaluation refused. Check local inputs.\n")


if __name__ == "__main__":
    main()
