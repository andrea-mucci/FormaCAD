"""Private occupancy adaptation with synthetic replay and protected evaluation."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

import formacad.eval.section_benchmark as section_benchmark_module
import formacad.models.section_field as section_field_module
import formacad.models.train_section_field as train_section_field_module
import formacad.data.topology_intake as topology_intake_module
import formacad.data.profile_examples as profile_examples_module
import formacad.eval.loft_scores as loft_scores_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check, inspect, targets


def digest(path):
    return sources_module.digest(path.read_bytes())


def check_release(weights, root):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    check(state.get("schema") == section_field_module.SCHEMA, "wrong occupancy checkpoint")
    if state.get("private"):
        index = digest(root / "bounded/index.jsonl")
        check(
            index in state.get("protected_indexes", []),
            "evaluation release was not protected during adaptation",
        )


def reference(tri, center, span):
    """Parity at registered cell centers. Never used as input evidence."""
    t = (tri - center) / span + 0.5
    low, high = t[:, :, 2].min(1), t[:, :, 2].max(1)
    u = (np.arange(32) + 0.5) / 32
    result = np.zeros((32, 32, 32), bool)
    for i, z in enumerate(u):
        row, x = loft_scores_module.intercepts(t[(low <= z) & (z < high)], z, u)
        events = np.zeros((32, 33), np.uint8)
        np.bitwise_xor.at(events, (row, np.searchsorted(u, x)), 1)
        result[i] = np.bitwise_xor.accumulate(events[:, :32], axis=1).T
    return result.ravel()


def inputs(tri):
    p, n, front, center, span = observations_module.frame(targets(tri)[1])
    return (
        section_field_module.evidence(p, n, front, section_field_module.grid().reshape(-1, 3)),
        center,
        span,
    )


def tensors(rows):
    return tuple(torch.from_numpy(np.concatenate(v)).float() for v in zip(*rows, strict=True))


def fit(model, real, replay, steps=150):
    generator = torch.Generator().manual_seed(2602)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    model.train()
    for _ in range(steps):
        batches = []
        for (x, y), n in ((real, 256), (replay, 768)):
            idx = torch.randint(len(y), (n,), generator=generator)
            batches.append((x[idx], y[idx]))
        x, y = map(torch.cat, zip(*batches, strict=True))
        loss = functional.binary_cross_entropy_with_logits(model(x).flatten(), y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
    return model.eval()


def train(weights, batch, protected, output):
    check(not output.exists(), "choose fresh output")
    parent = torch.load(weights, map_location="cpu", weights_only=True)
    check(not parent.get("private"), "start from the synthetic checkpoint")
    model = section_field_module.load(weights)
    topology_intake_module.load(batch, protected)
    release = batch / "release"
    inventory = sources_module.inventory(release / "inventory.jsonl")
    real = []
    fingerprints = set()
    for key, row in inventory.items():
        check(
            key.startswith("web26-") and row["rights"]["local_training"] == "allow",
            "expected approved browser training items",
        )
        tri = profile_examples_module.triangles(release, row)
        fp = inspect(tri)[0]["normalized_sha256"]
        check(fp not in fingerprints, "duplicate training mesh")
        fingerprints.add(fp)
        x, c, s = inputs(tri)
        real.append((x, reference(tri, c, s)))
    check(real, "empty training set")
    replay = [train_section_field_module.sample(i)[:2] for i in range(32)]
    model = fit(model, tensors(real), tensors(replay))
    metadata = dict(
        private=True,
        parent=digest(weights),
        batch=digest(batch / "train/manifest.json"),
        protected_indexes=sorted({digest(r / "index.jsonl") for r in protected}),
        training_meshes=sorted(fingerprints),
        meshes=len(real),
        steps=150,
        seed=2602,
        replayed_designs=len(replay),
    )
    output.mkdir(parents=True)
    torch.save(
        dict(schema=section_field_module.SCHEMA, model=model.state_dict(), **metadata),
        output / "model.pt",
    )
    sources_module.write(output / "manifest.json", metadata)


def iou(pred, truth):
    union = (pred | truth).sum()
    return float((pred & truth).sum() / union) if union else 1.0


@torch.inference_mode()
def evaluate(weights, adapted, root, output):
    check(not output.exists(), "choose fresh output")
    check_release(weights, root)
    check_release(adapted, root)
    state = torch.load(adapted, map_location="cpu", weights_only=True)
    check(state.get("private") and state.get("parent") == digest(weights), "wrong checkpoint pair")
    models = {
        "synthetic": section_field_module.load(weights),
        "adapted": section_field_module.load(adapted),
    }
    items = section_benchmark_module.release(root, per_project=True)
    check(not (set(state["training_meshes"]) & {fp for _, fp in items}), "training overlap")
    scores = []
    for row, fp in items:
        tri = profile_examples_module.triangles(root, row)
        check(inspect(tri)[0]["normalized_sha256"] == fp, "changed mesh")
        x, c, s = inputs(tri)
        pred = {k: model(torch.from_numpy(x)).flatten().numpy() >= 0 for k, model in models.items()}
        pred.update(points=x[:, 0] > 0.5, depth=x[:, 13] > 0.5)
        pred["intersection"] = pred["points"] & pred["depth"]
        truth = reference(tri, c, s)
        scores.append({k: iou(v, truth) for k, v in pred.items()})
    summary = {k: float(np.mean([r[k] for r in scores])) for k in scores[0]}
    sources_module.write(
        output,
        dict(
            projects=len(scores),
            mean_grid_iou=summary,
            per_project=scores,
            index=digest(root / "bounded/index.jsonl"),
            parent=digest(weights),
            adapted=digest(adapted),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    fit_args = sub.add_parser("train")
    score_args = sub.add_parser("evaluate")
    for p in [fit_args, score_args]:
        p.add_argument("--weights", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    fit_args.add_argument("--batch", type=Path, required=True)
    fit_args.add_argument("--protected", type=Path, nargs="+", required=True)
    fit_args.set_defaults(action=train)
    score_args.add_argument("--adapted", type=Path, required=True)
    score_args.add_argument("--root", type=Path, required=True)
    score_args.set_defaults(action=evaluate)
    os.umask(0o077)
    torch.set_num_threads(1)
    args = vars(parser.parse_args())
    args.pop("action")(**args)


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "F": "functional",
        "benchmark23": "section_benchmark_module",
        "field26": "section_field_module",
        "field26_train": "train_section_field_module",
        "intake24": "topology_intake_module",
        "learn18_data": "profile_examples_module",
        "loft19_eval": "loft_scores_module",
        "observations23": "observations_module",
        "o": "sources_module",
    },
)
