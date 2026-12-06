"""Frozen evaluation on a deterministic subset of a separate reviewed release."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import learn18_data as records, organic16 as o
from .organic16_mesh import inspect
from .unified19_data import arrays, executor, observations, read
from .unified19_eval import evaluate, frozen
from .unified19_train import verify

LIMIT = 40
ARCHIVE_LABELS = {"Creative Commons - Attribution", "Creative Commons - Public Domain Dedication"}


def permission(row):
    o.validate(row)
    rights = row["rights"]
    e = row.get("evidence", {})
    label = rights["license"]
    o.check(
        row.get("intended_use") == "evaluation_only"
        and rights.get("local_evaluation") == "allow"
        and rights["weight_release"] == "deny",
        "missing evaluation-only review",
    )
    o.check(
        label in ARCHIVE_LABELS | {"CC BY 4.0", "CC0 1.0"}
        and e.get("project_license") == e.get("file_license") == label
        and e.get("source") == row["source"]
        and e.get("dataset_revision") == row["revision"],
        "inconsistent project, file or revision evidence",
    )
    if label in ARCHIVE_LABELS:
        o.check(
            e.get("source_sha256") == row["sha256"] and len(row["revision"]) == 40,
            "unversioned license needs pinned original evidence",
        )


def release(root):
    rows = o.inventory(root / "inventory.jsonl")
    summary = read(root / "bounded/summary.json")
    o.check(summary["inventory_sha256"] == o.digest_lines(rows), "changed external inventory")
    fp = {}
    for line in o.blob(root / "bounded", "index.jsonl", o.LIMIT).splitlines():
        item = json.loads(line, object_pairs_hook=o.unique)
        k = item["asset_id"]
        o.check(k not in fp and rows.get(k) == item["provenance"], "external provenance mismatch")
        permission(rows[k])
        fp[k] = item["mesh"]["normalized_sha256"]
    o.check(
        len(fp) == summary["accepted"]
        and all(set(rows[k]["parent_asset_ids"]) <= fp.keys() for k in fp),
        "incomplete external index",
    )
    return rows, fp


def observed(job):
    i, root, row, fp = job
    meta, _, _ = inspect(records.triangles(root, row))
    o.check(meta["normalized_sha256"] == fp, "changed geometry")
    return observations((False, i, root, row))


def choose(rows, fp, old, families, signatures):
    group, similar = records.groups(rows, fp, signatures, families)
    blocked = {group[k] for k in old}
    selected = []
    for k in sorted(fp, key=lambda x: o.digest(("external19:" + x).encode())):
        if group[k] not in blocked:
            selected.append(k)
            blocked.add(group[k])
    return selected, similar


def run(cache, directory, root, output, workers):
    manifest, ledger = verify(cache)
    model, previous, training, _ = frozen(directory, Path(manifest["previous"]))
    rows, fp = release(root)
    old = {}
    for item in ledger["inventories"]:
        old.update(o.inventory(Path(item["path"]) / "inventory.jsonl"))
    o.check(not old.keys() & rows.keys(), "overlapping asset IDs")
    all_rows = old | rows
    fingerprints = ledger["normalized"] | fp
    candidates, _ = choose(all_rows, fingerprints, old, ledger["coarse_families"], {})
    candidates = candidates[:LIMIT]
    with executor(workers) as pool:
        mapper = pool.map if pool else map
        inputs = list(
            mapper(observed, [(i, root, rows[k], fp[k]) for i, k in enumerate(candidates)])
        )
    sig = {k: np.asarray(label, dtype="f4") for k, (_, label) in zip(candidates, inputs)}
    for partition in ("train", "holdout"):
        sig.update(zip(ledger[partition], arrays(cache, partition)[1], strict=True))
    kept, similar = choose(all_rows, fingerprints, old, ledger["coarse_families"], sig)
    keys = [k for k in candidates if k in kept]
    o.check(len(keys) > 1, "insufficient independent candidates")
    selected = [inputs[candidates.index(k)] for k in keys]
    stats, labels = [np.asarray(a, dtype="f4") for a in zip(*selected)]
    result = evaluate(model, previous, stats, labels)
    result.update(
        ids=keys,
        preselected=candidates,
        weights_sha256=training["weights_sha256"],
        inventory_sha256=o.digest((root / "inventory.jsonl").read_bytes()),
        sources=dict(Counter(rows[k]["evidence"]["dataset"] for k in keys)),
        overlap_with_training_creators=sorted(
            {rows[k]["creator_id"] for k in keys} & {old[k]["creator_id"] for k in ledger["train"]}
        ),
        similarity_links=[pair for pair in similar if any(k in rows for k in pair)],
        scope="Frozen transfer. Hash selection, one per group, then conservative signature filtering without replacement. Similarity checks are heuristic. Repeated rotations reuse the same objects. Descriptions are synthetic.",
    )
    o.write(output, result)
    print("External gallery", len(keys), "of", len(candidates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "model", "release", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    run(args.cache, args.model, args.release, args.output, args.workers)
