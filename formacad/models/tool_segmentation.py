"""Private retrospective transfer from reviewed Git meshes to protected Commons projects."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

import formacad.data.hull_intake as hull_intake_module
import formacad.data.cut_intake as cut_intake_module
import formacad.data.profile_examples as profile_examples_module
import formacad.data.sources as sources_module
import formacad.data.paired_cuts as paired_cuts_module
import formacad.models.segmentation as segmentation_module
import formacad.models.train_segmentation as train_segmentation_module


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=sources_module.unique)


def permitted(row, *, train):
    rights = row["rights"]
    return (
        row["status"] == "reviewed"
        and row["split"] == ("train" if train else "test")
        and row.get("intended_use") == ("training" if train else "evaluation_only")
        and not row["parent_asset_ids"]
        and rights.get("license") == "CC BY-SA 4.0"
        and rights.get("local_training" if train else "local_evaluation") == "allow"
        and rights.get("redistribution") == rights.get("weight_release") == "deny"
    )


def cohort(root, *, train):
    rows = list(paired_cuts_module.records(root))
    sources_module.check(
        all(permitted(row, train=train) for row, _ in rows), "ineligible ShareAlike record"
    )
    sources_module.check(len({fp for _, fp in rows}) == len(rows), "duplicate geometry")
    return rows


def replay(train, history, evidence, policy, evaluation):
    """Recreate each release with its original ordered exclusions, even if later reordered."""
    indexes = hull_intake_module.indexes(history)
    paths = dict(zip(indexes, history, strict=True))
    protected = hull_intake_module.indexes([root / "bounded" for root, _ in evaluation])
    sources_module.check(
        len(paths) == len(history)
        and protected
        and len(set(protected)) == len(protected)
        and set(protected) <= paths.keys(),
        "evaluation must be unique and in training exclusions",
    )

    def verify_test(pair):
        root, reviews = pair
        prior = read(root / "screening.json")["protected_indexes"]
        sources_module.check(set(prior) <= paths.keys(), "incomplete evaluation history")
        return cut_intake_module.run(
            reviews, "evaluation_only", [paths[k] for k in prior], root, verify=True
        )

    # No fitting occurs until all independent provenance and overlap checks pass.
    with ThreadPoolExecutor(max_workers=3) as pool:
        tests = [pool.submit(verify_test, pair) for pair in evaluation]
        expected = hull_intake_module.verify(train, "training", history, evidence, policy=policy)
        projects = set()
        for (root, _), result in zip(evaluation, tests, strict=True):
            count = result.result()
            rows = cohort(root, train=False)
            ids = {r["project_id"] for r, _ in rows}
            sources_module.check(
                count == len(rows) == len(ids) and not projects & ids,
                "incomplete or repeated test project",
            )
            projects.update(ids)
    rows = cohort(train, train=True)
    sources_module.check(len(rows) == expected, "incomplete training release")
    return rows, protected, len(projects)


def features(root, rows):
    data = []
    for row, fp in rows:
        labels, views = train_segmentation_module.samples(
            profile_examples_module.triangles(root, row), fp
        )
        for points, normals in views.values():
            data.append((segmentation_module.features(points, normals), labels >= 0))
    return tuple(np.concatenate(v) for v in zip(*data, strict=True))


def run(train, history, evidence, policy, evaluation, output):
    sources_module.check(
        history and not output.exists(), "supply history and a fresh private output"
    )
    paths = [*history, train / "bounded"]
    before = hull_intake_module.indexes(paths)
    print("Replaying private sources and split checks", flush=True)
    rows, protected, count = replay(train, history, evidence, read(policy), evaluation)
    print("Fitting on reviewed meshes", len(rows), flush=True)
    x, y = features(train, rows)
    rule = train_segmentation_module.control(x, y)
    net = train_segmentation_module.fit(x, y)
    meta = dict(
        schema=segmentation_module.SCHEMA,
        study="formacad.private.segment35.v1",
        private=True,
        license="CC BY-SA 4.0",
        redistribution="deny",
        weight_release="deny",
        retrospective=True,
        seed=3101,
        training_meshes=[fp for _, fp in rows],
        training_indexes=before[-1:],
        excluded_history=before[:-1],
        protected_indexes=protected,
        control=rule,
        parameters=sum(p.numel() for p in net.parameters()),
        points_with_augmentation=len(y),
        positive_rate=float(y.mean()),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "study"
        stage.mkdir(mode=0o700)
        torch.save(dict(model=net.state_dict(), **meta), stage / "model.pt")
        sources_module.write(stage / "manifest.json", meta)
        train_segmentation_module.evaluate(
            stage / "model.pt", [root for root, _ in evaluation], stage / "evaluation"
        )
        report = read(stage / "evaluation/summary.json")
        sources_module.check(
            report["projects"] == count and report["indexes"] == protected, "incomplete evaluation"
        )
        sources_module.check(
            hull_intake_module.indexes(paths) == before, "release changed during study"
        )
        stage.rename(output)
    return dict(projects=count, metrics=report["metrics"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "output", "evidence", "policy"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--evaluation",
        type=Path,
        nargs=2,
        metavar=("RELEASE", "REVIEWS"),
        action="append",
        required=True,
    )
    os.umask(0o077)
    torch.set_num_threads(1)
    print(run(**vars(parser.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "intake32": "hull_intake_module",
        "intake33": "cut_intake_module",
        "learn18_data": "profile_examples_module",
        "o": "sources_module",
        "pairs33": "paired_cuts_module",
        "segment31": "segmentation_module",
        "study": "train_segmentation_module",
    },
)
