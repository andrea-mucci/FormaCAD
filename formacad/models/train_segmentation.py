"""Learn substantial planar regions from connected facets. Keep all real artifacts private."""

import formacad.solvers.transfer as transfer_module
import argparse
import json
import os
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch.nn import functional

import formacad.eval.section_benchmark as section_benchmark_module
import formacad.data.reviewed_catalog as reviewed_catalog_module
import formacad.data.source_intake as source_intake_module
import formacad.data.profile_examples as profile_examples_module
import formacad.data.sources as sources_module
import formacad.models.segmentation as segmentation_module
from formacad.data.mesh_io import inspect


def patches(tri, normals, area):
    """Connected near-coplanar facets covering at least 2% of total surface area."""
    faces = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(-1, 3)
    edges = np.sort(np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2), axis=1)
    order = np.lexsort(edges.T)
    sources_module.check(np.array_equal(edges[order[::2]], edges[order[1::2]]), "expected manifold")
    a, b = (order // 3).reshape(-1, 2).T
    keep = np.linalg.norm(normals[a] - normals[b], axis=1) < 0.005
    graph = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(len(tri), len(tri)))
    _, labels = connected_components(graph, directed=False)
    mass = np.bincount(labels, weights=area)
    average = (
        np.column_stack([np.bincount(labels, weights=area * v) for v in normals.T]) / mass[:, None]
    )
    drift = np.zeros(len(mass))
    np.maximum.at(drift, labels, np.linalg.norm(normals - average[labels], axis=1))
    valid = (mass >= 0.02) & (drift <= 0.01)
    return np.where(valid[labels], labels, -1)


def samples(tri, fp):
    meta, n, w = inspect(tri)
    sources_module.check(meta["normalized_sha256"] == fp, "changed mesh")
    labels = patches(tri, n, w)
    # Match organic16_mesh.targets point draws, retaining triangle IDs only for supervision.
    rng = np.random.default_rng(16)
    i = rng.choice(len(tri), size=2048, p=w)
    u, v = rng.random((2, len(i), 1))
    r = np.sqrt(u)
    a, b, c = tri[i].transpose(1, 0, 2)
    p = ((1 - r) * a + r * (1 - v) * b + r * v * c).astype(np.float32)
    normal = n[i].astype(np.float32)
    noise = np.random.default_rng([31, int(fp[:16], 16)])
    return labels[i], dict(
        clean=(p, normal),
        noisy=(
            p + noise.normal(size=p.shape) * np.ptp(p, axis=0).max() * 0.001,
            normal + noise.normal(size=normal.shape) * 0.04,
        ),
    )


def permitted(row):
    rights = row["rights"]
    return (
        row["status"] == "reviewed"
        and row["split"] == "train"
        and row.get("intended_use") == "training"
        and not row["parent_asset_ids"]
        and rights.get("local_training") == "allow"
        and rights.get("license")
        in (
            "CC0 1.0",
            "CC BY 4.0",
            "Creative Commons - Attribution",
            "Creative Commons - Public Domain Dedication",
        )
    )


def training(roots, protect):
    blocked, sigs = reviewed_catalog_module.protection(protect)
    coarse = [s["coarse"] for s in sigs]
    seen = set()
    rejected = {}
    data = []
    ids = []
    for root in roots:
        rows = sources_module.inventory(root.parent / "inventory.jsonl")
        summary = json.loads((root / "summary.json").read_text())
        sources_module.check(
            summary["inventory_sha256"] == sources_module.digest_lines(rows), "stale inventory"
        )
        for item, _ in transfer_module.records([root]):
            row = rows[item["asset_id"]]
            sources_module.check(
                row == item["provenance"] and item["split"] == "train" and permitted(row),
                "ineligible training asset",
            )
            fp = item["mesh"]["normalized_sha256"]
            tags = reviewed_catalog_module.tags(row, fp)
            if tags & blocked or fp in seen:
                rejected[fp] = "identity"
                continue
            labels, views = samples(profile_examples_module.triangles(root.parent, row), fp)
            if source_intake_module.near(source_intake_module.describe(views["clean"][0]), coarse):
                rejected[fp] = "similar"
                continue
            seen.add(fp)
            ids.append(fp)
            for p, n in views.values():
                data.append((segmentation_module.features(p, n), labels >= 0))
        print("training meshes", len(ids), flush=True)
    sources_module.check(data, "no eligible training meshes")
    return tuple(np.concatenate(v) for v in zip(*data, strict=True)), ids, rejected


def fit(x, y):
    torch.manual_seed(3101)
    net = segmentation_module.model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    x, y = torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)
    sources_module.check(y.any() and not y.all(), "need both classes")
    for _ in range(25):
        for i in torch.randperm(len(x)).split(2048):
            loss = functional.binary_cross_entropy_with_logits(net(x[i]).flatten(), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def control(x, y):
    # Select a single normal/plane support rule on training points only.
    best = (-1, None, None)
    for j in range(segmentation_module.WIDTH):
        if j % 8 < 3:
            continue
        for threshold in (0.15, 0.3, 0.5, 0.7, 0.9):
            pred = x[:, j] >= threshold
            iou = (pred & y).sum() / max(1, (pred | y).sum())
            best = max(best, (iou, j, threshold))
    return list(best[1:])


def run(roots, protect, output):
    output.mkdir(parents=True)
    (x, y), ids, rejected = training(roots, protect)
    meta = dict(
        private=True,
        schema=segmentation_module.SCHEMA,
        training_meshes=ids,
        rejected=rejected,
        control=control(x, y),
        positive_rate=float(y.mean()),
        protected_indexes=[
            sources_module.digest((p / "index.jsonl").read_bytes()) for p in protect
        ],
        training_indexes=[sources_module.digest((p / "index.jsonl").read_bytes()) for p in roots],
    )
    net = fit(x, y)
    meta["parameters"] = sum(p.numel() for p in net.parameters())
    torch.save(dict(model=net.state_dict(), **meta), output / "model.pt")
    sources_module.write(output / "manifest.json", meta)


def counts(actual, predicted):
    return np.array(
        [(actual & predicted).sum(), (~actual & predicted).sum(), (actual & ~predicted).sum()]
    )


def region_counts(actual, predicted):
    """One-to-one maximum cardinality matches with at least 50% point overlap."""
    a, ai, na = np.unique(actual, return_inverse=True, return_counts=True)
    b, bi, nb = np.unique(predicted, return_inverse=True, return_counts=True)
    common = np.zeros((len(a), len(b)), dtype=int)
    np.add.at(common, (ai, bi), 1)
    valid = (2 * common >= na[:, None] + nb - common)[a >= 0][:, b >= 0]
    i, j = linear_sum_assignment(valid.astype(int), maximize=True)
    hits = int(valid[i, j].sum())
    return np.array([hits, valid.shape[1] - hits, valid.shape[0] - hits])


def metrics(values):
    tp, fp, fn = map(int, values)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        iou=tp / max(1, tp + fp + fn),
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
    )


def score(net, rule, labels, views, totals):
    j, t = rule
    report = {}
    for name, (p, n) in views.items():
        x = segmentation_module.features(p, n)
        with torch.inference_mode():
            prob = net(torch.from_numpy(x)).sigmoid().flatten().numpy()
        for method, scores in (
            ("geometry", (x[:, j] >= t).astype(float)),
            ("learned", prob),
        ):
            groups = segmentation_module.regions(p, n, scores)
            key = f"{name}_{method}_instances"
            c = region_counts(labels, groups)
            totals[key] = totals.get(key, 0) + c
            report[key] = metrics(c)
            for stage, mask in (("point", scores >= 0.5), ("grouped", groups >= 0)):
                key = f"{name}_{method}_{stage}"
                c = counts(labels >= 0, mask)
                totals[key] = totals.get(key, 0) + c
                report[key] = metrics(c)
    return report


def evaluate(weights, roots, output):
    output.mkdir(parents=True)
    j, t = torch.load(weights, map_location="cpu", weights_only=True)["control"]
    totals = {}
    projects = set()
    for root in roots:
        net = segmentation_module.load(weights, root=root)
        for row, fp in section_benchmark_module.release(root, per_project=True):
            sources_module.check(row["project_id"] not in projects, "repeated evaluation project")
            projects.add(row["project_id"])
            labels, views = samples(profile_examples_module.triangles(root, row), fp)
            report = score(net, (j, t), labels, views, totals)
            sources_module.write(output / f"{len(projects):03}.json", dict(mesh=fp, metrics=report))
    sources_module.write(
        output / "summary.json",
        dict(
            projects=len(projects),
            weights=sources_module.digest(weights.read_bytes()),
            indexes=[
                sources_module.digest((p / "bounded/index.jsonl").read_bytes()) for p in roots
            ],
            metrics={k: metrics(v) for k, v in totals.items()},
        ),
    )


def demo(output):
    """Small end-to-end check that requires no external geometry or private weights."""
    import formacad.cli.section_demo as section_demo_module
    import formacad.data.tube_intake as tube_intake_module
    import formacad.data.sweep_examples as sweep_examples_module

    output.mkdir(parents=True)
    data = []
    for name in ("holder", "cup"):
        tri = section_demo_module.fixture(name)
        labels, views = samples(tri, inspect(tri)[0]["normalized_sha256"])
        for p, n in views.values():
            data.append((segmentation_module.features(p, n), labels >= 0))
    x, y = (np.concatenate(v) for v in zip(*data, strict=True))
    net = fit(x, y)
    rule = control(x, y)
    torch.save(
        dict(
            schema=segmentation_module.SCHEMA,
            private=False,
            protected_indexes=[],
            model=net.state_dict(),
            control=rule,
        ),
        output / "model.pt",
    )
    trials = {
        "fork": section_demo_module.fixture("fork"),
        "handle": section_demo_module.fixture("handle"),
        "bridge": tube_intake_module.mesh(tube_intake_module.recipe(0, True)),
        "sweep": sweep_examples_module.mesh(sweep_examples_module.recipe(0, True)),
    }
    totals = {}
    for tri in trials.values():
        labels, views = samples(tri, inspect(tri)[0]["normalized_sha256"])
        score(net, rule, labels, views, totals)
    sources_module.write(
        output / "summary.json",
        dict(
            training=["holder", "cup"],
            evaluation=list(trials),
            control=rule,
            metrics={k: metrics(v) for k, v in totals.items()},
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train")
    train.add_argument("--train", type=Path, nargs="+", required=True)
    train.add_argument("--protect", type=Path, nargs="+", required=True)
    test = commands.add_parser("evaluate")
    test.add_argument("--weights", type=Path, required=True)
    test.add_argument("--root", type=Path, nargs="+", required=True)
    demo_parser = commands.add_parser("demo")
    for p in (train, test, demo_parser):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    if args.action == "demo":
        demo(args.output)
    elif args.action == "train":
        run(args.train, args.protect, args.output)
    else:
        evaluate(args.weights, args.root, args.output)


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "benchmark23": "section_benchmark_module",
        "catalog28": "reviewed_catalog_module",
        "intake22": "source_intake_module",
        "learn18_data": "profile_examples_module",
        "o": "sources_module",
        "seg": "segmentation_module",
    },
)
