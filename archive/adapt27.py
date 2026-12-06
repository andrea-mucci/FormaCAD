"""Private high-resolution adaptation and paired grid evaluation on protected projects."""

import argparse
import os
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch

from . import adapt26, benchmark23, field26, field27, field27_train, generate26, intake24
from . import learn18_data, observations23, organic16 as o
from .organic16_mesh import check, inspect, targets


def label_audit(y, genus):
    """Measure discretization loss separately. Training always uses the unfiltered labels."""
    from . import generate25, geometry27

    solid, cleanup = geometry27.material(y, 0.5)
    try:
        estimate = int(generate25.tunnels(solid))
    except ValueError:
        estimate = None
    return dict(
        source_genus=int(genus),
        occupied=int(y.sum()),
        components=int(ndi.label(y)[1]),
        dominant_tunnels=estimate,
        **cleanup,
    )


def cells(tri, rng, genus):
    p, n, front, c, s = observations23.frame(targets(tri)[1])
    y = generate26.raster(tri, c, s, 64)
    band = ndi.binary_dilation(y) ^ ndi.binary_erosion(y)
    check(y.any(), "empty registered occupancy")
    idx = np.r_[rng.choice(y.size, 8192, replace=False), rng.choice(np.flatnonzero(band), 4096)]
    q = field26.grid(64).reshape(-1, 3)[idx]
    return (field27.evidence(p, n, front, q), y.ravel()[idx]), label_audit(y, genus)


def train(weights, batch, protected, output):
    check(not output.exists(), "choose fresh output")
    parent = torch.load(weights, map_location="cpu", weights_only=True)
    check(not parent.get("private"), "start from the synthetic checkpoint")
    model = field27.load(weights)
    intake24.load(batch, protected)
    release = batch / "release"
    inventory = o.inventory(release / "inventory.jsonl")
    real = []
    fingerprints = set()
    audits = {}
    rng = np.random.default_rng(2702)
    for row in inventory.values():
        check(
            row["rights"]["local_training"] == "allow"
            and row["split"] == "train"
            and row["intended_use"] == "training",
            "need reviewed training rows",
        )
        tri = learn18_data.triangles(release, row)
        mesh = inspect(tri)[0]
        fp = mesh["normalized_sha256"]
        check(fp not in fingerprints, "duplicate training geometry")
        fingerprints.add(fp)
        # Reviewed intake accepts one closed triangular shell per mesh.
        genus = 1 - (mesh["vertices"] - len(tri) // 2) // 2
        samples, audits[fp] = cells(tri, rng, genus)
        real.append(samples)
        print(f"sampled {len(real)}/{len(inventory)}", flush=True)
    check(real, "empty training set")
    replay = [field27_train.sample(i) for i in range(32)]
    check([r[2] for r in replay] == parent["training"][:32], "changed synthetic replay")
    model = adapt26.fit(model, adapt26.tensors(real), adapt26.tensors([r[:2] for r in replay]))
    meta = dict(
        private=True,
        parent=adapt26.digest(weights),
        batch=adapt26.digest(batch / "train/manifest.json"),
        protected_indexes=sorted({adapt26.digest(r / "index.jsonl") for r in protected}),
        training_meshes=sorted(fingerprints),
        meshes=len(real),
        label_audits=audits,
        steps=150,
        cell_seed=2702,
        update_seed=2602,
        replayed_designs=32,
    )
    output.mkdir(parents=True)
    torch.save(dict(schema=field27.SCHEMA, model=model.state_dict(), **meta), output / "model.pt")
    o.write(output / "manifest.json", meta)


def evaluate(weights, adapted, root, output, parent26=None):
    check(not output.exists(), "choose fresh output")
    field27_train.synthetic(weights, field27.SCHEMA)
    models = {"synthetic": field27.load(weights)}
    training_meshes = set()
    if adapted is not None:
        field27.check_release(adapted, root)
        state = torch.load(adapted, map_location="cpu", weights_only=True)
        check(
            state.get("private") and state.get("parent") == adapt26.digest(weights),
            "wrong checkpoint pair",
        )
        training_meshes.update(state["training_meshes"])
        models["adapted"] = field27.load(adapted)
    if parent26 is not None:
        field27_train.synthetic(parent26, field26.SCHEMA)
        original = field26.load(parent26)
    items = benchmark23.release(root, per_project=True)
    check(
        items and not (training_meshes & {fp for _, fp in items}),
        "training overlap or empty evaluation",
    )
    scores = []
    diagnostics = []
    for row, fp in items:
        tri = learn18_data.triangles(root, row)
        check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
        p, n, front, c, s = observations23.frame(targets(tri)[1])
        fine = field27.infer(models, (p, n, front), 64)
        coarse = field27.infer({"coarse": models["synthetic"]}, (p, n, front), 32)["coarse"]
        fine["coarse"] = coarse.repeat(2, 0).repeat(2, 1).repeat(2, 2)
        if parent26 is not None:
            fine["gen26"] = field27_train.reference26(original, (p, n, front), field26.grid(64))
        truth = generate26.raster(tri, c, s, 64)
        check(truth.any(), "empty registered occupancy")
        band = ndi.binary_dilation(truth) ^ ndi.binary_erosion(truth)
        row_metrics = {k: field27_train.metrics(v >= 0.5, truth, band) for k, v in fine.items()}
        diagnostics.append(row_metrics)
        scores.append({k: v["iou"] for k, v in row_metrics.items()})
        print(f"evaluated {len(scores)}/{len(items)}", flush=True)
    summary = {k: float(np.mean([r[k] for r in scores])) for k in scores[0]}
    o.write(
        output,
        dict(
            projects=len(scores),
            mean_grid_iou=summary,
            per_project=scores,
            mean_metrics={
                k: {m: float(np.mean([r[k][m] for r in diagnostics])) for m in diagnostics[0][k]}
                for k in diagnostics[0]
            },
            project_metrics=diagnostics,
            index=adapt26.digest(root / "bounded/index.jsonl"),
            parent26=adapt26.digest(parent26) if parent26 is not None else None,
            parent=adapt26.digest(weights),
            adapted=adapt26.digest(adapted) if adapted is not None else None,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    fit = sub.add_parser("train")
    score = sub.add_parser("evaluate")
    for p in [fit, score]:
        p.add_argument("--weights", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    fit.add_argument("--batch", type=Path, required=True)
    fit.add_argument("--protected", type=Path, nargs="+", required=True)
    fit.set_defaults(action=train)
    score.add_argument(
        "--adapted", type=Path, help="Include private adaptation on a protected release"
    )
    score.add_argument("--parent26", type=Path, help="Optional synthetic Gen-26 comparison at 64³")
    score.add_argument("--root", type=Path, required=True)
    score.set_defaults(action=evaluate)
    os.umask(0o077)
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    args.pop("action")(**args)
