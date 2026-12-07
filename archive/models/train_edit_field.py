"""Adapt a synthetic occupancy model to reviewed meshes and missing cameras."""

import formacad.data.hull_intake as hull_intake_module
import formacad.data.profile_examples as profile_examples_module
import formacad.data.sources as sources_module
import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional

import formacad.models.section_field as section_field_module
import formacad.models.spatial_field as spatial_field_module
import formacad.models.edit_field as edit_field_module
import formacad.cli.field_generation as field_generation_module
import formacad.data.observations as observations_module
import formacad.data.paired_cuts as paired_cuts_module
import formacad.models.tool_segmentation as tool_segmentation_module
from formacad.models.train_spatial_field import metrics as grid_metrics
from formacad.data.mesh_io import check, targets

SEEDS = (3701, 3702, 3703)


def cases(obs, seed):
    p, n, front = obs[:3]
    yield "full", (p, n, front)
    rng = np.random.default_rng(seed)
    i = rng.choice(len(p), 512, replace=False)
    a = p[i] + rng.normal(0, 0.003, (512, 3))
    b = n[i] + rng.normal(0, 0.04, (512, 3))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    for key, keep in (("sparse", range(3)), ("x", [0]), ("y", [1]), ("z", [2]), ("points", [])):
        yield key, (a, b, [v if j in keep else None for j, v in enumerate(front)])


def examples(root, row, fp, train):
    tri = profile_examples_module.triangles(root, row)
    meta, arrays = targets(tri)
    check(meta["normalized_sha256"] == fp, "changed mesh")
    # Register once, then simulate camera loss. All methods know the same box.
    obs = observations_module.frame(arrays)
    truth = field_generation_module.raster(tri, *obs[3:], 32).flatten()
    check(truth.any(), "empty target")
    q = section_field_module.grid().reshape(-1, 3)
    seed = int(fp[:16], 16)
    rng = np.random.default_rng(seed)
    for key, view in cases(obs, seed):
        idx = rng.choice(len(q), 4096, replace=False) if train else np.arange(len(q))
        x = np.concatenate(
            [edit_field_module.evidence(*view, q[j]) for j in np.array_split(idx, 2)]
        )
        yield key, x, truth[idx]


def fit(base, x, y, seed):
    torch.manual_seed(seed)
    net = edit_field_module.model(base)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0007)
    check(y.any() and not y.all(), "expected both classes")
    for _ in range(1000):
        i = torch.randint(len(y), (1024,))
        loss = functional.binary_cross_entropy_with_logits(net(x[i]).flatten(), y[i])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
    return net.eval()


def metrics(pred, true):
    pred, true = (v.reshape((32,) * 3) for v in (pred, true))
    band = ndimage.binary_dilation(true) ^ ndimage.binary_erosion(true)
    return grid_metrics(pred, true, band)


def aggregate(results):
    """Equal weight per mesh and seed within each observation condition."""
    groups = {}
    for row in results:
        key = "baseline" if row["model"] == "baseline" else "adapted"
        groups.setdefault(row["condition"], {}).setdefault(key, []).append(row)
    return {
        case: {
            method: {
                k: float(np.mean([r[k] for r in rows]))
                for k in (
                    "iou",
                    "components_exact",
                    "section_pairs_exact",
                    "section_holes_exact",
                    "boundary_error",
                )
            }
            for method, rows in methods.items()
        }
        for case, methods in groups.items()
    }


def sources(batches, evaluation):
    """Replay chronological exclusions before pooling compatible releases."""
    blocked = set()
    tests = []
    for root, _ in evaluation:
        for row, fp in tool_segmentation_module.cohort(root, train=False):
            blocked.update(paired_cuts_module.identities(row, fp))
            tests.append((root, row, fp))
    training = []
    seen = set()
    indexes = []
    snapshots = []
    for root, evidence, policy, history_file in batches:
        history = [Path(t) for t in history_file.read_text().splitlines()]
        paths = history + [root / "bounded"]
        before = hull_intake_module.indexes(paths)
        check(set(indexes) <= set(before[:-1]), "missing earlier training exclusion")
        rows, protected, count = tool_segmentation_module.replay(
            root, history, evidence, tool_segmentation_module.read(policy), evaluation
        )
        check(count == len(tests), "incomplete evaluation")
        for row, fp in rows:
            paired_cuts_module.eligible(row, fp, blocked)
            check(fp not in seen, "duplicate training mesh")
            seen.add(fp)
            training.append((root, row, fp))
        indexes.append(before[-1])
        snapshots.append((paths, before))
    check(training and tests, "empty split")
    return (
        training,
        tests,
        snapshots,
        dict(
            training_indexes=indexes,
            protected_indexes=protected,
            training_meshes=[fp for _, _, fp in training],
            test_meshes=[fp for _, _, fp in tests],
        ),
    )


def score(test, nets):
    results = []
    with torch.inference_mode():
        for item in test:
            for key, features, truth in examples(*item, False):
                for name, net in nets.items():
                    logits = net(torch.from_numpy(features)).flatten().numpy()
                    check(np.isfinite(logits).all(), "nonfinite prediction")
                    results.append(
                        dict(
                            mesh=item[2],
                            condition=key,
                            model=name,
                            **metrics(logits >= 0, truth),
                        )
                    )
    return results


def run(batch, evaluation, base, output):
    check(not output.exists(), "use a fresh private output")
    state = torch.load(base, map_location="cpu", weights_only=True)
    check(
        state.get("schema") == spatial_field_module.SCHEMA
        and not state.get("private")
        and set(state) == {"schema", "model", "training"}
        and len(set(state["training"])) == 192,
        "use original synthetic Gen-27 weights",
    )
    original = spatial_field_module.Model()
    original.load_state_dict(state["model"])
    original.eval()
    train, test, snapshots, meta = sources(batch, evaluation)
    print("Verified training and evaluation meshes", len(train), len(test), flush=True)
    size = len(train) * 6 * 4096
    x = torch.empty(size, spatial_field_module.WIDTH + 1)
    y = torch.empty(size)
    offset = 0
    for item in train:
        for _, features, truth in examples(*item, True):
            end = offset + len(truth)
            x[offset:end] = torch.from_numpy(features)
            y[offset:end] = torch.from_numpy(truth)
            offset = end
    check(offset == size, "incomplete training observations")
    meta.update(
        schema=edit_field_module.SCHEMA,
        private=True,
        license="CC BY-SA 4.0",
        weight_release="deny",
        redistribution="deny",
        retrospective=True,
        base_sha256=sources_module.digest(base.read_bytes()),
        queries=len(y),
        parameters=sum(p.numel() for p in edit_field_module.model().parameters()),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "study"
        stage.mkdir(mode=0o700)
        nets = {"baseline": edit_field_module.model(original).eval()}
        hashes = {}
        for seed in SEEDS:
            path = stage / f"{seed}.pt"
            net = fit(original, x, y, seed)
            torch.save(dict(model=net.state_dict(), seed=seed, **meta), path)
            hashes[str(seed)] = sources_module.digest(path.read_bytes())
            nets[str(seed)] = edit_field_module.load(path)
        results = score(test, nets)
        for paths, before in snapshots:
            check(hull_intake_module.indexes(paths) == before, "release changed during study")
        sources_module.write(
            stage / "summary.json",
            dict(**meta, weights=hashes, results=results, means=aggregate(results)),
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch",
        type=Path,
        nargs=4,
        metavar=("TRAIN", "EVIDENCE", "POLICY", "HISTORY"),
        action="append",
        required=True,
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        nargs=2,
        metavar=("TEST", "REVIEWS"),
        action="append",
        required=True,
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "field26": "section_field_module",
        "field27": "spatial_field_module",
        "field37": "edit_field_module",
        "generate26": "field_generation_module",
        "observations23": "observations_module",
        "pairs33": "paired_cuts_module",
        "s": "tool_segmentation_module",
    },
)
