"""Extend a reviewed Commons training batch and derive surface topology labels."""

import argparse
from collections import Counter
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import intake22 as prior, organic16 as o, organic16_mesh as mesh
from .organic16_mesh import check


def loop_count(faces, above):
    """Join intersected edges by vertex IDs. Plateaus use the limit from above."""
    opposite = np.roll(faces, -1, axis=1)
    cut = above[faces] != above[opposite]
    edges = np.sort(np.stack((faces[cut], opposite[cut]), axis=1), axis=1)
    _, ids, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    check(len(ids) and np.all(counts == 2), "expected closed section")
    a, b = ids.reshape(-1, 2).T
    graph = coo_matrix((np.ones_like(a), (a, b)), shape=(len(counts),) * 2)
    return int(connected_components(graph, directed=False, return_labels=False))


def topology(tri):
    meta, _, _ = mesh.inspect(tri)
    # A single closed triangular manifold has 2E = 3F and chi = 2 - 2g.
    twice_chi = 2 * meta["vertices"] - meta["faces"]
    check(twice_chi <= 4 and twice_chi % 4 == 0, "invalid Euler characteristic")
    vertices, indices = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    z = vertices[:, 2]
    fractions = (np.arange(16) + 0.5) / 16
    planes = z.min() + np.ptp(z) * fractions
    return dict(
        normalized_sha256=meta["normalized_sha256"],
        genus=1 - twice_chi // 4,
        z_loops=[loop_count(faces, z > h) for h in planes],
    )


def verified(batch):
    prior.load(batch / "train")
    manifest = prior.data.read(batch / "train/manifest.json")
    root = batch / "release"
    rows = o.inventory(root / "inventory.jsonl")
    pages = prior.data.read(root / "historical-evidence.json")
    check(
        rows == manifest["provenance"] and pages == manifest["archive"],
        "prior review changed",
    )
    seen = set()
    for item, _ in prior.transfer18.records([root / "bounded"]):
        key = item["asset_id"]
        check(
            item["split"] == "train" and item["provenance"] == rows[key],
            "training index changed",
        )
        seen.add(key)
    check(seen == rows.keys(), "incomplete training index")
    return manifest


def extend(root, previous, protected, output, workers=1):
    check(not output.exists() and 1 <= workers <= 4, "fresh output and 1–4 workers required")
    old = verified(previous)
    indexes = {o.digest((path / "index.jsonl").read_bytes()) for path in protected}
    check(set(old["protected_indexes"]) <= indexes, "missing earlier protected index")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        batch = Path(tmp) / "batch"
        prior.prepare(root, protected, batch, previous / "release", workers=workers)
        new = verified(batch)
        check(set(new["reserved"]) == set(old["ids"]), "previous assets no longer eligible")
        check(new["new"], "no new distinct training assets")
        labels = {}
        release = batch / "release"
        for item, _ in prior.transfer18.records([release / "bounded"]):
            row = item["provenance"]
            raw = o.asset(release, row, o.LIMIT)
            label = topology(mesh.read_mesh(raw, ".stl"))
            check(
                label["normalized_sha256"] == item["mesh"]["normalized_sha256"],
                "mesh identity changed",
            )
            labels[item["asset_id"]] = label
        summary = dict(
            total=len(labels),
            new=len(new["new"]),
            retained=len(new["reserved"]),
            genus=dict(sorted(Counter(v["genus"] for v in labels.values()).items())),
            varying_loop_count=sum(len(set(v["z_loops"])) > 1 for v in labels.values()),
        )
        o.write(
            batch / "train/topology.json",
            dict(
                schema="formacad.private.topology23.v1",
                parent_manifest_sha256=o.digest((previous / "train/manifest.json").read_bytes()),
                manifest_sha256=o.digest((batch / "train/manifest.json").read_bytes()),
                summary=summary,
                labels=labels,
            ),
        )
        batch.rename(output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    os.umask(0o077)
    print(extend(**vars(parser.parse_args())))
