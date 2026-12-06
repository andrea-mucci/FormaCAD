"""Exercise a frozen Gen-37 field on a protected historical release through STEP."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from . import benchmark28, benchmark33, field37, field37_train, grid28, observations23
from . import organic16 as o, organic37_capture
from .organic16_mesh import check, targets


def run(root, weights, condition, output):
    state = torch.load(weights, map_location="cpu", weights_only=True)
    check(
        state.get("schema") == field37.SCHEMA and state.get("private") is True, "wrong checkpoint"
    )
    index = benchmark28.digest(root / "bounded/index.jsonl")
    check(index in state["protected_indexes"], "unprotected release")
    digest = benchmark28.digest(weights)
    output.mkdir(parents=True)
    o.write(
        output / "manifest.json", dict(index=index, weights=digest, condition=condition, side=32)
    )
    rows = []
    for i, item in enumerate(grid28.cohort(root)):
        project, tri = grid28.source(root, item)
        fp = item[1]
        check(fp in state["test_meshes"] and fp not in state["training_meshes"], "bad split")
        obs = observations23.frame(targets(tri)[1])
        cases = dict(field37_train.cases(obs, int(fp[:16], 16)))
        check(condition in cases, "unknown condition")
        points, normals, cameras = cases[condition]
        d = output / f"case-{i:03}"
        d.mkdir()
        views = {"depth_" + k: v for k, v in zip("xyz", cameras, strict=True) if v is not None}
        np.savez_compressed(
            d / "input.npz",
            points=points,
            normals=normals,
            center_mm=obs[3],
            span_mm=obs[4],
            **views,
        )
        field37.export(weights, d / "input.npz", d / "field.npz", 32)
        try:
            decision = organic37_capture.convert(d / "field.npz", d / "candidate")
        except (ValueError, np.linalg.LinAlgError) as exc:
            row = dict(project=project, score=None, reason=str(exc))
        else:
            check(decision["weights"] == digest, "changed weights")
            row = dict(project=project, score=benchmark33.measure(tri, d / "candidate"))
        o.write(d / "score.json", row)
        rows.append(row)
    check(
        rows
        and benchmark28.digest(weights) == digest
        and benchmark28.digest(root / "bounded/index.jsonl") == index,
        "empty or changed replay",
    )
    valid = [r["score"] for r in rows if r["score"]]
    result = dict(
        projects=len(rows),
        returned=len(valid),
        same_genus=sum(v["same_genus"] for v in valid),
        mean_all=sum(v["iou"] for v in valid) / len(rows),
    )
    o.write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--condition", choices=("full", "sparse", "x", "y", "z", "points"), default="full"
    )
    os.umask(0o077)
    torch.set_num_threads(1)
    print(run(**vars(parser.parse_args())))
