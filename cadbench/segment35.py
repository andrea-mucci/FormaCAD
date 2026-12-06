"""Private retrospective transfer from reviewed Git meshes to protected Commons projects."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import intake32, intake33, learn18_data, organic16 as o, pairs33, segment31
from . import segment31_train as study


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=o.unique)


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
    rows = list(pairs33.records(root))
    o.check(all(permitted(row, train=train) for row, _ in rows), "ineligible ShareAlike record")
    o.check(len({fp for _, fp in rows}) == len(rows), "duplicate geometry")
    return rows


def replay(train, history, evidence, policy, evaluation):
    """Recreate each release with its original ordered exclusions, even if later reordered."""
    indexes = intake32.indexes(history)
    paths = dict(zip(indexes, history, strict=True))
    protected = intake32.indexes([root / "bounded" for root, _ in evaluation])
    o.check(
        len(paths) == len(history)
        and protected
        and len(set(protected)) == len(protected)
        and set(protected) <= paths.keys(),
        "evaluation must be unique and in training exclusions",
    )

    def verify_test(pair):
        root, reviews = pair
        prior = read(root / "screening.json")["protected_indexes"]
        o.check(set(prior) <= paths.keys(), "incomplete evaluation history")
        return intake33.run(
            reviews, "evaluation_only", [paths[k] for k in prior], root, verify=True
        )

    # No fitting occurs until all independent provenance and overlap checks pass.
    with ThreadPoolExecutor(max_workers=3) as pool:
        tests = [pool.submit(verify_test, pair) for pair in evaluation]
        expected = intake32.verify(train, "training", history, evidence, policy=policy)
        projects = set()
        for (root, _), result in zip(evaluation, tests, strict=True):
            count = result.result()
            rows = cohort(root, train=False)
            ids = {r["project_id"] for r, _ in rows}
            o.check(
                count == len(rows) == len(ids) and not projects & ids,
                "incomplete or repeated test project",
            )
            projects.update(ids)
    rows = cohort(train, train=True)
    o.check(len(rows) == expected, "incomplete training release")
    return rows, protected, len(projects)


def features(root, rows):
    data = []
    for row, fp in rows:
        labels, views = study.samples(learn18_data.triangles(root, row), fp)
        for points, normals in views.values():
            data.append((segment31.features(points, normals), labels >= 0))
    return tuple(np.concatenate(v) for v in zip(*data, strict=True))


def run(train, history, evidence, policy, evaluation, output):
    o.check(history and not output.exists(), "supply history and a fresh private output")
    paths = [*history, train / "bounded"]
    before = intake32.indexes(paths)
    print("Replaying private sources and split checks", flush=True)
    rows, protected, count = replay(train, history, evidence, read(policy), evaluation)
    print("Fitting on reviewed meshes", len(rows), flush=True)
    x, y = features(train, rows)
    rule = study.control(x, y)
    net = study.fit(x, y)
    meta = dict(
        schema=segment31.SCHEMA,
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
        o.write(stage / "manifest.json", meta)
        study.evaluate(stage / "model.pt", [root for root, _ in evaluation], stage / "evaluation")
        report = read(stage / "evaluation/summary.json")
        o.check(
            report["projects"] == count and report["indexes"] == protected, "incomplete evaluation"
        )
        o.check(intake32.indexes(paths) == before, "release changed during study")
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
