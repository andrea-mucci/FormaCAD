"""Freeze and measure an evaluation-only mesh panel. Only aggregates leave local storage."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import unicodedata

import numpy as np
from scipy import ndimage


def require(condition):
    if not condition:
        raise ValueError("invalid or changed evaluation input")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True, indent=2)


def read(path):
    return json.loads(path.read_bytes())


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def key(row):
    return row["mesh"]["normalized_sha256"]


def identity(row):
    info = row["provenance"]
    return {
        (field, normalized(info[field]))
        for field in (
            "creator_id",
            "creator_credit",
            "project_id",
            "family_id",
            "source",
            "asset_id",
            "sha256",
        )
        if info.get(field)
    } | {("mesh", key(row))}


def order(value):
    return digest(("standing-v1:" + value).encode())


def creator_keys(row):
    return [
        field + ":" + normalized(row["provenance"][field])
        for field in ("creator_id", "creator_credit")
        if row["provenance"].get(field) and normalized(row["provenance"][field])
    ]


def creator_groups(rows):
    """Join transitive aliases exactly as in the standing evaluation freeze."""
    parent = {}

    def root(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for row in rows:
        names = creator_keys(row)
        for name in names:
            root(name)
        if len(names) == 2:
            a, b = sorted(map(root, names))
            parent[b] = a
    return {name: root(name) for name in parent}


def select(rows, size=200, min_creators=50):
    """Reserve across creator aliases, then draw round-robin independently of outcomes."""
    require(size >= min_creators >= 2)
    owners_by_name = creator_groups(rows)
    blocked = set()
    excluded = set()
    available = []
    for row in rows:
        names = creator_keys(row)
        if row["provenance"].get("intended_use") != "evaluation_only":
            blocked.update(identity(row))
            excluded.update(owners_by_name[name] for name in names)
        else:
            available.append(row)
    groups = defaultdict(dict)
    owners = {}
    for row in available:
        names = creator_keys(row)
        if len(names) != 2 or owners_by_name[names[0]] in excluded or blocked & identity(row):
            continue
        owner = order(owners_by_name[names[0]])
        require(owners.setdefault(key(row), owner) == owner)
        groups[owner][key(row)] = row
    require(len(groups) >= min_creators and len(owners) >= size)
    ranked = sorted(
        (rank, author, fp)
        for author, part in groups.items()
        for rank, fp in enumerate(sorted(part, key=order))
    )[:size]
    picks = [(author, groups[author][fp]) for _, author, fp in ranked]
    counts = dict(
        available=len(set(map(key, available))),
        eligible=len(owners),
        eligible_creators=len(groups),
        attempts=len(picks),
        creators=len({a for a, _ in picks}),
        legacy_train_tag=sum(r["split"] == "train" for _, r in picks),
    )
    return picks, counts


def inventory(index_list):
    locations = [Path(line).resolve(strict=True) for line in index_list.read_text().splitlines()]
    require(locations and len(set(locations)) == len(locations))
    rows = []
    sources = []
    for folder in locations:
        path = folder / "index.jsonl"
        raw = path.read_bytes()
        sources.append(digest(raw))
        for line in raw.splitlines():
            row = json.loads(line)
            rows.append(dict(row, root=str(folder.parent)))
    return rows, sources


def training_keys(manifests):
    """Explicitly check all user-supplied training releases against the role screen."""
    require(manifests)
    trained = set()
    for path in manifests:
        data = read(path)
        if "groups" in data:
            rows = data["groups"]["train"]
        elif "releases" in data:
            rows = data["releases"]["training"]["rows"]
        else:
            rows = data["rows"]
        require(rows)
        trained.update(row["key"] for row in rows)
    return trained


def freeze(index_list, training, output):
    rows, sources = inventory(index_list)
    trained = training_keys(training)
    require(
        trained
        <= {key(r) for r in rows if r["provenance"].get("intended_use") != "evaluation_only"}
    )
    require(
        trained.isdisjoint(
            key(r) for r in rows if r["provenance"].get("intended_use") == "evaluation_only"
        )
    )
    picks, counts = select(rows)
    panel = [dict(group=g, key=key(r), root=r["root"], source=r["provenance"]) for g, r in picks]
    counts["training_keys_checked"] = len(trained)
    output.mkdir(mode=0o700, parents=True)
    path = output / "panel.json"
    write(
        path,
        dict(
            version=1,
            private=True,
            sources=sources,
            training=list(map(file_hash, training)),
            counts=counts,
            panel=panel,
        ),
    )
    (output / "panel.sha256").write_text(file_hash(path))
    return dict(
        counts,
        available_creator_ids=len(
            {
                normalized(r["provenance"]["creator_id"])
                for r in rows
                if r["provenance"].get("intended_use") == "evaluation_only"
                and r["provenance"].get("creator_id")
            }
        ),
    )


def frozen(root):
    path = root / "panel.json"
    require(file_hash(path) == (root / "panel.sha256").read_text())
    data = read(path)
    rows = data["panel"]
    require(
        data["version"] == 1
        and data["private"] is True
        and len(rows) == len({r["key"] for r in rows}) == data["counts"]["attempts"] >= 200
        and len({r["group"] for r in rows}) == data["counts"]["creators"] >= 50
        and all(r["source"]["intended_use"] == "evaluation_only" for r in rows)
    )
    return rows


def prepare_one(job):
    from formacad.data import profile_examples
    from formacad.data import mesh_io
    from formacad.data import observations
    from formacad.data import aperture_intake

    path, row = job
    try:
        tri = profile_examples.triangles(Path(row["root"]), row["source"])
        meta, obs = mesh_io.targets(tri)
        require(meta["normalized_sha256"] == row["key"])
        _, _, _, center, span = observations.frame(obs)
        target = aperture_intake.raster(tri, center, span, 32)
        require(target.any())
        with path.open("xb") as stream:
            np.savez_compressed(stream, **obs, truth=target, extent=np.array(meta["extent_mm"]))
        return file_hash(path)
    except (ValueError, RuntimeError, OSError, KeyError, ArithmeticError):
        return None


def prepare(root, output, workers):
    rows = frozen(root)
    require(1 <= workers <= 8)
    output.mkdir(mode=0o700, parents=True)
    jobs = [(output / f"{i}.npz", r) for i, r in enumerate(rows)]
    with ProcessPoolExecutor(workers) as pool:
        hashes = list(pool.map(prepare_one, jobs))
    write(
        output / "manifest.json",
        dict(private=True, panel=file_hash(root / "panel.json"), hashes=hashes),
    )
    return dict(attempts=len(rows), prepared=sum(bool(x) for x in hashes))


def inputs(root, cache):
    rows = frozen(root)
    meta = read(cache / "manifest.json")
    require(meta["private"] is True and meta["panel"] == file_hash(root / "panel.json"))
    for i, (row, sha) in enumerate(zip(rows, meta["hashes"], strict=True)):
        arrays = None
        if sha:
            path = cache / f"{i}.npz"
            require(file_hash(path) == sha)
            with np.load(path, allow_pickle=False) as data:
                arrays = dict(data)
        yield row, arrays


def ends(grid):
    z = np.flatnonzero(grid.any((1, 2)))
    return grid[z[[0, -1]]] if len(z) else np.zeros((2, 32, 32), bool)


def topology(mask):
    """Digital section topology, with 4-connected material and 8-connected void."""
    return ndimage.label(mask)[1], ndimage.label(~np.pad(mask, 1), np.ones((3, 3)))[1] - 1


def measure(pred, target):
    require(pred.shape == target.shape == (2, 32, 32))
    union = (pred | target).sum((1, 2))
    require((union > 0).all())
    return dict(
        section_iou=float(((pred & target).sum((1, 2)) / union).mean()),
        exact_sections=float(
            all(topology(a) == topology(b) for a, b in zip(pred, target, strict=True))
        ),
    )


def bootstrap(groups, values):
    """Equal creator weighting. A resample is shared across columns for paired contrasts."""
    groups = np.asarray(groups)
    values = np.asarray(values, float)
    require(len(values) == len(groups) and values.ndim == 2 and np.isfinite(values).all())
    means = np.stack([values[groups == g].mean(0) for g in sorted(set(groups))])
    require(len(means) >= 2)
    weights = np.random.default_rng(4301).multinomial(
        len(means), np.full(len(means), 1 / len(means)), size=10000
    )
    draws = weights @ means / len(means)
    return np.stack([means.mean(0), *np.quantile(draws, [0.025, 0.975], axis=0)], axis=1).tolist()


def features(job):
    from formacad.models import train_edit_field
    from formacad.data import fusion_examples
    from formacad.data import observations

    row, arrays = job
    if arrays is None:
        return None
    frame = observations.frame(arrays)
    views = dict(train_edit_field.cases(frame, int(row["key"][:16], 16)))
    clean, rays = fusion_examples.encode(*views["full"])
    noisy, _ = fusion_examples.encode(*views["sparse"])
    cache = dict(clean=clean, noisy=noisy, rays=rays)
    return np.stack(
        [fusion_examples.view(cache, mode) for mode in fusion_examples.CONDITIONS]
    ), ends(arrays["truth"])


def models(parent_paths, studies, device):
    import torch
    from formacad.models import metric_encoder
    from formacad.models import feedback_encoder

    require(len(parent_paths) == len(studies) == 2)
    require(len(set(map(file_hash, parent_paths))) == 2)
    result = []
    for parent, study in zip(parent_paths, studies, strict=True):
        schedules = set()
        model = metric_encoder.load(parent)
        heads = {"parent": model}
        for arm in ("direct", "feedback"):
            path = study / (arm + ".pt")
            info = torch.load(path, map_location="cpu", weights_only=True)
            require(info["hashes"]["parent"] == file_hash(parent) and info["arm"] == arm)
            schedules.add((info["seed"], info["steps"], info["hashes"]["dataset"]))
            net = feedback_encoder.load(path)
            require(
                all(
                    torch.equal(v, net.parent.state_dict()[k])
                    for k, v in model.state_dict().items()
                )
            )
            heads[arm] = net.model
        require(len(schedules) == 1)
        result.append({k: v.to(device).eval() for k, v in heads.items()})
    return result


def predict_sections(nets, case, device):
    import torch
    from formacad.models import channel_encoder
    from formacad.models import late_fusion

    features_array, target = case
    labels = {}
    with torch.inference_mode():
        x = torch.from_numpy(features_array).to(device)
        blank = x.new_zeros(1, channel_encoder.NOBS, channel_encoder.WIDTH)
        for heads in nets:
            raw = late_fusion.evidence(heads["parent"].field(x).sigmoid())
            predictions = {"raw": raw[:, :2]}
            for arm, head in heads.items():
                predictions[arm] = head.bridge(blank, raw)[1].sigmoid()
            for arm, prob in predictions.items():
                labels.setdefault(arm, []).append(
                    [measure(y, target) for y in prob.cpu().numpy() >= 0.5]
                )
    return labels


def interval(values):
    return dict(mean=values[0], low=values[1], high=values[2])


def section_summary(groups, records):
    arms = ("raw", "parent", "direct", "feedback")
    answer = {}
    for metric in ("section_iou", "exact_sections"):
        values = np.array(
            [
                [np.mean([[m[metric] for m in seed] for seed in r[a]]) if r else 0.0 for a in arms]
                for r in records
            ]
        )
        matrix = np.column_stack((values, values[:, 1:] - values[:, :1]))
        names = [*arms, *[k + "_minus_raw" for k in arms[1:]]]
        answer[metric] = {
            k: interval(v) for k, v in zip(names, bootstrap(groups, matrix), strict=True)
        }
        answer[metric]["by_seed"] = [
            {
                a: interval(v)
                for a, v in zip(
                    arms,
                    bootstrap(
                        groups,
                        [
                            [np.mean([m[metric] for m in row[a][i]]) if row else 0.0 for a in arms]
                            for row in records
                        ],
                    ),
                    strict=True,
                )
            }
            for i in range(2)
        ]
    return dict(
        attempts=len(groups),
        creators=len(set(groups)),
        measured=sum(bool(r) for r in records),
        conditions_per_mesh=6,
        legacy_assumptions=False,
        **answer,
    )


def sections(root, cache, parents, studies, output, device, workers):
    import torch

    torch.set_num_threads(1)
    require(1 <= workers <= 4)
    nets = models(parents, studies, device)
    output.mkdir(mode=0o700, parents=True)
    groups = []
    records = []
    with ProcessPoolExecutor(workers) as pool:
        iterator = iter(inputs(root, cache))
        while True:
            from itertools import islice

            jobs = list(islice(iterator, workers * 2))
            if not jobs:
                break
            for (row, _), case in zip(jobs, pool.map(features, jobs), strict=True):
                groups.append(row["group"])
                records.append(predict_sections(nets, case, device) if case else None)
    result = section_summary(groups, records)
    write(output / "summary.json", result)
    write(
        output / "evidence.json",
        dict(
            private=True,
            panel=file_hash(root / "panel.json"),
            models=list(
                map(
                    file_hash,
                    [*parents, *[s / (a + ".pt") for s in studies for a in ("direct", "feedback")]],
                )
            ),
            groups=groups,
            records=records,
        ),
    )
    return result


def solid_topology(grid):
    """Betti numbers of the union of closed occupied cubes (26 solid, 6 void)."""
    solid = ndimage.label(grid, np.ones((3, 3, 3)))[1]
    void = ndimage.label(~np.pad(grid, 1))[1] - 1

    def expand(mask, axis):
        pads = [(0, 0)] * 3
        pads[axis] = (1, 0)
        left = np.pad(mask, pads)
        return left | np.roll(left, -1, axis)

    faces = [expand(grid, i) for i in range(3)]
    edges = [expand(faces[i], (i + 1) % 3) for i in range(3)]
    vertices = expand(edges[0], 2)
    chi = int(
        vertices.sum() - sum(x.sum() for x in edges) + sum(x.sum() for x in faces) - grid.sum()
    )
    return solid, solid + void - chi, void


def registered(arrays, *, allow_legacy_assumptions=False):
    """Normalize from observation metadata only. No physical units are inferred."""
    require(allow_legacy_assumptions is True)
    from formacad.data import observations

    _, _, _, center, span = observations.frame(arrays)
    scale = 60.0 / max(span)
    shift = np.array([0.0, 0.0, span[2] * scale / 2])
    return (
        dict(
            points_mm=(arrays["points_mm"] - center) * scale + shift,
            normals=arrays["normals"],
            center_mm=shift,
            depth_mm=arrays["depth_mm"] * scale,
            mask=arrays["mask"],
            pitch_mm=np.asarray(arrays["pitch_mm"] * scale),
        ),
        span * scale,
        scale,
    )


FAILURES = (ValueError, RuntimeError, ArithmeticError, IndexError, np.linalg.LinAlgError)


def score_recipe(recipe, obs, span, extent, target, held):
    from formacad.data import fluted
    from formacad.data import aperture_intake
    from formacad.models import feedback
    from formacad.data import feedback_examples
    from formacad.solvers import feedback_fit

    tri = fluted.mesh(recipe)
    pred = aperture_intake.raster(tri, obs["center_mm"], span, 32)
    dims = np.ptp(tri.reshape(-1, 3), axis=0)
    result = measure(ends(pred), ends(target))
    result.update(
        exact_solid=float(solid_topology(pred) == solid_topology(target)),
        errors=np.abs(dims - extent).tolist(),
        held=bool(held),
        confidence=None,
    )
    try:
        rendered = feedback_examples.render(recipe, obs)
        mismatch = feedback_fit.mismatch(
            feedback.planes(obs), feedback.planes(rendered), float(obs["pitch_mm"])
        )
        if np.isfinite(mismatch):
            result["confidence"] = -float(mismatch)
    except FAILURES:
        pass
    return result


def ladder_one(job):
    arrays, base, weights, allow_legacy_assumptions = job
    require(allow_legacy_assumptions is True)
    from formacad.solvers import fluted_fit
    from formacad.models import feedback_encoder
    from formacad.eval import baselines

    if arrays is None:
        return None
    obs, span, scale = registered(arrays, allow_legacy_assumptions=allow_legacy_assumptions)

    def evaluate(make):
        try:
            recipe, held = make()
            return score_recipe(recipe, obs, span, arrays["extent"] * scale, arrays["truth"], held)
        except FAILURES:
            return None

    def solve(draft, counts=None):
        recipe, fit = fluted_fit.refine(obs, draft)
        conflict = counts is not None and counts != [recipe["channels"], recipe["through"]]
        return recipe, bool(fit["questions"]) or conflict

    fixed = dict(
        median=evaluate(lambda: (base.median, False)),
        box=evaluate(lambda: (base.box(obs), False)),
        nearest=evaluate(lambda: (base.nearest(obs), False)),
        solver=evaluate(lambda: solve(base.median)),
    )
    result = []
    for path in weights:
        net = baselines.model(path)
        try:
            review = feedback_encoder.infer(net, obs)[0]
            raw = evaluate(lambda: (review["recipe"], review["section_conflict"]))
            fitted = evaluate(lambda: solve(review["recipe"], review["section_counts"]))
        except FAILURES:
            raw = fitted = None
        result.append(dict(**fixed, network=raw, network_solver=fitted))
    return result


def ladder_summary(groups, records):
    from formacad.eval.baselines import RUNGS, risk_curve

    require(len(groups) == len(records))
    rows = [r if r else [{}, {}] for r in records]
    require(all(len(row) == 2 for row in rows))
    result = dict(
        attempts=len(rows),
        creators=len(set(groups)),
        fits=2,
        legacy_assumptions=True,
        units="normalized_longest_observed_span_60",
        rungs={},
    )
    for arm in RUNGS:
        valid = [seed[arm] for row in rows for seed in row if seed.get(arm)]
        scored = [r for r in valid if r["confidence"] is not None]
        curve = risk_curve(
            [r["confidence"] for r in scored], [r["exact_solid"] for r in scored], 2 * len(rows)
        )
        # Publish only grouped operating points. A tie is never split.
        points = [
            max((p for p in curve if p["coverage"] <= target), key=lambda p: p["acted"])
            for target in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
        paired = [
            (seed[arm]["errors"], seed["box"]["errors"])
            for row in rows
            for seed in row
            if seed.get(arm) and seed.get("box")
        ]
        result["rungs"][arm] = dict(
            scored=len(valid),
            held=sum(r["held"] for r in valid),
            mae_xyz=np.mean([r["errors"] for r in valid], 0).tolist() if valid else None,
            paired_box_count=len(paired),
            mae_minus_box=np.mean([np.subtract(x, y) for x, y in paired], 0).tolist()
            if paired
            else None,
            risk=[{k: p[k] for k in ("coverage", "risk", "acted")} for p in points],
        )
    for metric in ("section_iou", "exact_sections", "exact_solid"):
        values = np.array(
            [
                [np.mean([s[a][metric] if s.get(a) else 0.0 for s in row]) for a in RUNGS]
                for row in rows
            ]
        )
        contrasts = ("box", "nearest", "solver")
        matrix = np.column_stack(
            [
                values,
                *[values[:, RUNGS.index("network")] - values[:, RUNGS.index(k)] for k in contrasts],
            ]
        )
        intervals = bootstrap(groups, matrix)
        for arm, v in zip(RUNGS, intervals[: len(RUNGS)], strict=True):
            result["rungs"][arm][metric] = interval(v)
        result[metric + "_network_minus"] = {
            k: interval(v) for k, v in zip(contrasts, intervals[len(RUNGS) :], strict=True)
        }
    return result


def finish_ladder(root, cache, dataset, weights, output, records):
    groups = [r["group"] for r in frozen(root)]
    report = ladder_summary(groups, records)
    write(
        output / "evidence.json",
        dict(
            private=True,
            panel=file_hash(root / "panel.json"),
            cache=file_hash(cache / "manifest.json"),
            training=file_hash(dataset / "manifest.json"),
            models=list(map(file_hash, weights)),
            groups=groups,
            records=records,
        ),
    )
    write(output / "summary.json", report)
    return report


def ladder(root, cache, dataset, weights, output, workers, allow_legacy_assumptions):
    require(allow_legacy_assumptions is True and 1 <= workers <= 4)
    from formacad.eval import baselines

    baselines.verified_weights(weights, dataset)
    base = baselines.Baselines(dataset)
    output.mkdir(mode=0o700, parents=True)
    with ProcessPoolExecutor(workers) as pool:
        jobs = ((a, base, weights, allow_legacy_assumptions) for _, a in inputs(root, cache))
        records = list(pool.map(ladder_one, jobs))
    return finish_ladder(root, cache, dataset, weights, output, records)


def same_report(actual, expected):
    """Allow only floating-point reduction roundoff between BLAS implementations."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys())
        for k, v in expected.items():
            same_report(actual[k], v)
    elif isinstance(expected, list):
        require(isinstance(actual, list))
        for a, b in zip(actual, expected, strict=True):
            same_report(a, b)
    elif isinstance(expected, float):
        require(np.isclose(actual, expected, rtol=0, atol=1e-12))
    else:
        require(type(actual) is type(expected) and actual == expected)


def verify(
    root, cache, index_list, training, parents, studies, dataset, section_results, ladder_results
):
    """Rebuild both summaries from local evidence. No new inference or private output."""
    from formacad.eval import baselines

    rows = frozen(root)
    panel = read(root / "panel.json")
    inventory_rows, sources = inventory(index_list)
    require(panel["sources"] == sources and panel["training"] == list(map(file_hash, training)))
    trained = training_keys(training)
    require(
        trained.isdisjoint(
            key(r)
            for r in inventory_rows
            if r["provenance"].get("intended_use") == "evaluation_only"
        )
    )
    picks, counts = select(inventory_rows)
    require(panel["counts"] == dict(counts, training_keys_checked=len(trained)))
    for row, (group, source) in zip(rows, picks, strict=True):
        require(
            row["group"] == group
            and row["key"] == key(source)
            and row["source"] == source["provenance"]
        )
    groups = [r["group"] for r in rows]
    observed = [arrays is not None for _, arrays in inputs(root, cache)]
    inputs_hash = file_hash(cache / "manifest.json")
    section = read(section_results / "evidence.json")
    recipe = read(ladder_results / "evidence.json")
    for evidence in (section, recipe):
        require(evidence["private"] is True and evidence["panel"] == file_hash(root / "panel.json"))
        require(evidence["groups"] == groups)
        for prepared, record in zip(observed, evidence["records"], strict=True):
            require(prepared == (record is not None))
    for row in section["records"]:
        if row is not None:
            require(set(row) == {"raw", "parent", "direct", "feedback"})
            require(
                all(len(seeds) == 2 and all(len(s) == 6 for s in seeds) for seeds in row.values())
            )
    for row in recipe["records"]:
        if row is not None:
            require(len(row) == 2 and all(set(seed) == set(baselines.RUNGS) for seed in row))
            require(all(row[0][arm] == row[1][arm] for arm in baselines.RUNGS[:4]))
    weights = [study / "feedback.pt" for study in studies]
    models_to_check = [
        *parents,
        *[s / (arm + ".pt") for s in studies for arm in ("direct", "feedback")],
    ]
    require(section["models"] == list(map(file_hash, models_to_check)))
    require(recipe["models"] == list(map(file_hash, weights)))
    require(
        recipe["cache"] == inputs_hash
        and recipe["training"] == file_hash(dataset / "manifest.json")
    )
    baselines.verified_weights(weights, dataset)
    baselines.Baselines(dataset)  # Verify the 768 source captures against the training manifest.
    section_report = section_summary(groups, section["records"])
    recipe_report = ladder_summary(groups, recipe["records"])
    same_report(read(section_results / "summary.json"), section_report)
    same_report(read(ladder_results / "summary.json"), recipe_report)
    return dict(verified=True, sections=section_report, ladder=recipe_report)


@contextmanager
def quiet():
    """Suppress native library diagnostics and worker tracebacks as well as Python prints."""
    descriptors = [os.dup(i) for i in (1, 2)]
    try:
        with open(os.devnull, "w") as sink:
            for i in (1, 2):
                os.dup2(sink.fileno(), i)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for i, fd in enumerate(descriptors, 1):
            os.dup2(fd, i)
            os.close(fd)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, "Invalid arguments. See --help.\n")


def main(argv=None):
    parser = Parser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for action in (freeze, prepare, sections, ladder):
        cmd = commands.add_parser(action.__name__)
        cmd.set_defaults(action=action)
        cmd.add_argument("--output", required=True, type=Path)
        if action is freeze:
            cmd.add_argument("--index-list", required=True, type=Path)
            cmd.add_argument("--training", required=True, type=Path, nargs="+")
        else:
            cmd.add_argument("--root", required=True, type=Path)
            cmd.add_argument("--workers", type=int, default=2)
        if action in (sections, ladder):
            cmd.add_argument("--cache", required=True, type=Path)
        if action is sections:
            cmd.add_argument("--parents", required=True, type=Path, nargs=2)
            cmd.add_argument("--studies", required=True, type=Path, nargs=2)
            cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if action is ladder:
            cmd.add_argument("--dataset", required=True, type=Path)
            cmd.add_argument("--weights", required=True, type=Path, nargs=2)
            cmd.add_argument("--allow-legacy-assumptions", action="store_true")
    cmd = commands.add_parser("verify")
    cmd.set_defaults(action=verify)
    for flag in ("root", "cache", "index-list", "dataset", "section-results", "ladder-results"):
        cmd.add_argument("--" + flag, type=Path, required=True)
    for flag in ("parents", "studies", "training"):
        cmd.add_argument(
            "--" + flag, type=Path, required=True, nargs="+" if flag == "training" else 2
        )
    args = vars(parser.parse_args(argv))
    try:
        with quiet():
            if "output" in args:
                output = args["output"].resolve()
                require(not output.is_relative_to(Path(__file__).resolve().parents[2]))
                require(not any((p / ".git").exists() for p in [output, *output.parents]))
            result = args.pop("action")(**args)
    except Exception:
        raise SystemExit(
            "Evaluation stopped. Check private inputs, permissions and output freshness."
        ) from None
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
