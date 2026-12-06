"""Private publisher transfer study using isolated Gen-32 printer releases."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import intake32, learn18_data, organic16 as o, segment31, segment31_train as study


def permitted(row):
    rights = row["rights"]
    return (
        row["status"] == "reviewed"
        and row["split"] == "train"
        and row["intended_use"] == "training"
        and row["creator_id"] == "github-prusa3d"
        and not row["parent_asset_ids"]
        and rights.get("license") in {"GPL-2.0", "GPL-3.0"}
        and rights.get("local_training") == "allow"
        and rights.get("redistribution") == rights.get("weight_release") == "deny"
    )


def training(root):
    rows = o.inventory(root / "inventory.jsonl")
    ids, data = [], []
    for line in (root / "bounded/index.jsonl").read_text().splitlines():
        item = json.loads(line, object_pairs_hook=o.unique)
        row = rows.pop(item["asset_id"])
        o.check(row == item["provenance"] and permitted(row), "ineligible printer training record")
        fp = item["mesh"]["normalized_sha256"]
        o.check(fp not in ids, "duplicate training shape")
        labels, views = study.samples(learn18_data.triangles(root, row), fp)
        for p, n in views.values():
            data.append((segment31.features(p, n), labels >= 0))
        ids.append(fp)
    o.check(ids and not rows, "incomplete printer training records")
    return ids, tuple(np.concatenate(v) for v in zip(*data, strict=True))


def run(train, evaluation, history, output, evidence):
    o.check(history and not output.exists(), "supply history and a fresh private output")
    test = evaluation / "bounded"
    paths = [*history, test, train / "bounded"]
    before = intake32.indexes(paths)
    # Replay publisher, license, digest, identity and similarity checks before fitting.
    print("Checking evaluation against history", flush=True)
    intake32.verify(evaluation, "evaluation_only", history, evidence)
    print("Checking training against history and evaluation", flush=True)
    expected = intake32.verify(train, "training", [*history, test], evidence)
    print("Training on reviewed printer meshes", expected, flush=True)
    ids, (x, y) = training(train)
    o.check(len(ids) == expected, "incomplete training release")
    rule = study.control(x, y)
    net = study.fit(x, y)
    meta = dict(
        schema=segment31.SCHEMA,
        private=True,
        redistribution="deny",
        weight_release="deny",
        study="formacad.private.segment32.v1",
        training_meshes=ids,
        training_indexes=before[-1:],
        protected_indexes=before[-2:-1],
        excluded_history=before[:-2],
        control=rule,
        parameters=sum(p.numel() for p in net.parameters()),
        positive_rate=float(y.mean()),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "study"
        stage.mkdir(mode=0o700)
        torch.save(dict(model=net.state_dict(), **meta), stage / "model.pt")
        o.write(stage / "manifest.json", meta)
        study.evaluate(stage / "model.pt", [evaluation], stage / "evaluation")
        o.check(intake32.indexes(paths) == before, "release changed during study")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "evaluation", "output", "evidence"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--history", type=Path, nargs="+", required=True)
    os.umask(0o077)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
