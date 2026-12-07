"""Fit a private point-to-depth matching model on reviewed local surface pools."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

import formacad.data.source_catalog as source_catalog_module
import formacad.models.primitives as primitives_module
import formacad.data.sources as sources_module
from formacad.data.profile_examples import inspect_all, split, triangles
from formacad.kernel.profile_geometry import descriptors, normalize, project, rotate, sample
from formacad.models.profile_network import Metric, fit

POSES = 7
TRIALS = 3


def pair(tri, rng, rotated):
    # Recompute each modality's own bounding frame. No shared scale or pose metadata.
    points = normalize(rotate(tri, rng) if rotated else tri)
    views = normalize(rotate(tri, rng) if rotated else tri)
    return sample(points, rng), project(views)


def train_item(job):
    i, path, row = job
    tri = triangles(path, row)
    rng = np.random.default_rng([1801, i])
    return [descriptors(*pair(tri, rng, j > 0))[:2] for j in range(POSES)]


def test_item(job):
    i, path, row = job
    tri = triangles(path, row)
    return [pair(tri, np.random.default_rng([1850 + j, i]), j > 0) for j in range(TRIALS + 1)]


def metrics(scores):
    return dict(
        points_to_views=source_catalog_module.recall(scores),
        views_to_points=source_catalog_module.recall(scores.T),
    )


@torch.inference_mode()
def evaluate(pairs, model, baselines):
    clouds, images = [torch.from_numpy(np.stack(group)) for group in zip(*pairs)]
    p, v, sp, sv = [
        torch.tensor(np.stack(group), dtype=torch.float32)
        for group in zip(*(descriptors(*item) for item in pairs))
    ]
    scores = {
        "sorted_spans": -torch.linalg.vector_norm(sp[:, None] - sv, dim=2),
        "raw_statistics": -torch.linalg.vector_norm(p[:, None] - v, dim=2),
        "standard_statistics": functional.normalize(model.standard(p, 0))
        @ functional.normalize(model.standard(v, 1)).T,
        "learned": -torch.linalg.vector_norm(model(p, 0)[:, None] - model(v, 1), dim=2),
    }
    for name, encoder in baselines.items():
        vector = encoder.geometry(clouds, images)
        scores[name] = vector["points"] @ vector["views"].T
    return {k: metrics(value.numpy()) for k, value in scores.items()}


def pool(reports, n):
    result = {}
    for name in reports[0]:
        result[name] = {}
        for direction in reports[0][name]:
            count = {key: sum(r[name][direction][key] for r in reports) for key in ("top1", "top5")}
            result[name][direction] = dict(
                **count,
                recall_at_1=count["top1"] / (n * len(reports)),
                recall_at_5=count["top5"] / (n * len(reports)),
            )
    return result


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    sources_module.check(
        state["schema"] == "formacad.private.metric18.euclidean.v1", "unknown metric"
    )
    model = Metric()
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def encode(model, arrays):
    """Return separate Euclidean point and view vectors for trusted local Gen-16 arrays."""
    cloud, images = primitives_module.features(arrays)
    p, v, _, _ = descriptors(cloud.numpy(), images.numpy())
    return tuple(model(torch.tensor(x, dtype=torch.float32), j) for j, x in enumerate((p, v)))


def run(datasets, prior, families, output, mapper=map):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    roots = [*prior, *datasets]
    rows, paths, fp, sig = inspect_all(roots, mapper)
    locked = set().union(
        *(sources_module.inventory(root / "inventory.jsonl").keys() for root in prior)
    )
    assignment = split(rows, fp, sig, families, locked)
    assignment["inventories"] = [
        dict(
            path=str(root.resolve()),
            sha256=sources_module.digest((root / "inventory.jsonl").read_bytes()),
            prior=root in prior,
        )
        for root in roots
    ]
    sources_module.write(output / "split.json", assignment)
    train, test = assignment["train"], assignment["holdout"]
    print("Train", len(train), "holdout", len(test), flush=True)

    def jobs(keys):
        return [(i, paths[k], rows[k]) for i, k in enumerate(keys)]

    data = []
    for i, item in enumerate(mapper(train_item, jobs(train)), 1):
        data.append(item)
        if i % 10 == 0:
            print("Training inputs", i, "of", len(train), flush=True)
    model = fit(torch.tensor(np.array(data), dtype=torch.float32))
    split_sha = sources_module.digest((output / "split.json").read_bytes())
    path = output / "model.pt"
    torch.save(
        dict(
            schema="formacad.private.metric18.euclidean.v1",
            model=model.state_dict(),
            split_sha256=split_sha,
            private=True,
        ),
        path,
    )
    model = load(path)
    weights = dict(
        gen17=primitives_module.DEFAULT, gen17_pose=primitives_module.DEFAULT.with_name("pose17.pt")
    )
    baselines = {k: primitives_module.load(p) for k, p in weights.items()}
    print("Evaluating held-out galleries", flush=True)
    gallery = list(mapper(test_item, jobs(test)))
    trials = [evaluate(batch, model, baselines) for batch in zip(*gallery)]
    n = len(test)
    result = dict(
        scope="Private development holdout. Point and depth instances share a source mesh. Rotated trials repeat the same gallery and are not independent objects.",
        train=len(train),
        holdout=n,
        train_poses=POSES,
        rotated_trials=TRIALS,
        train_groups=len({assignment["group"][k] for k in train}),
        holdout_groups=len(assignment["held_groups"]),
        creator_overlap=assignment["creator_overlap"],
        credit_overlap=assignment["credit_overlap"],
        parameters=sum(p.numel() for p in model.parameters()),
        uniform_top1=1 / n,
        uniform_top5=min(5, n) / n,
        split_sha256=split_sha,
        weights_sha256=sources_module.digest(path.read_bytes()),
        baseline_sha256={k: sources_module.digest(p.read_bytes()) for k, p in weights.items()},
        aligned=trials[0],
        rotated=pool(trials[1:], n),
        per_rotation=trials[1:],
    )
    sources_module.write(output / "summary.json", result)
    print(json.dumps({k: result[k]["learned"] for k in ("aligned", "rotated")}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--prior", type=Path, action="append", default=[])
    parser.add_argument("--families", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    families = (
        json.loads(args.families.read_text(), object_pairs_hook=sources_module.unique)
        if args.families
        else {}
    )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    os.umask(0o077)
    if args.workers == 1:
        run(args.dataset, args.prior, families, args.output)
    else:
        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool_workers:
            run(args.dataset, args.prior, families, args.output, pool_workers.map)


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "catalog17": "source_catalog_module",
        "multi17": "primitives_module",
        "o": "sources_module",
    },
)
