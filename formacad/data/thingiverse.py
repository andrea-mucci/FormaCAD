"""Prepare reviewed Thingi10K originals for private point and depth training."""

import formacad.models.profile_learning as profile_learning_module
import argparse
import io
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

import formacad.data.profile_examples as profile_examples_module
import formacad.data.sources as sources_module
import formacad.solvers.transfer as transfer_module
import formacad.data.loft_examples as loft_examples_module
from formacad.kernel.profile_geometry import describe
from formacad.data.mesh_io import check, targets

REPOSITORY = "https://github.com/Thingi10K/Thingi10K"
CODE_REVISION = "cbac53559cfade2c4ffb2ef1ae8cae88462eaed4"
DATASET = "https://huggingface.co/datasets/Thingi10K/Thingi10K"
REVISION = "2d5d3b2f3cd3711028ad75b12788c13b25559ec6"
LICENSES = {"Creative Commons - Attribution", "Creative Commons - Public Domain Dedication"}


def permission(row, archive):
    sources_module.validate(row)
    rights = row["rights"]
    check(
        row.get("intended_use") == "training" and row["split"] == "train",
        "explicit training review required",
    )
    check(
        not row["parent_asset_ids"] and row.get("caption") is None,
        "reviewed standalone geometry only",
    )
    check(
        rights["redistribution"] == rights["weight_release"] == "deny", "private release required"
    )
    e = row["evidence"]
    f, project = archive["file"], archive["project"]
    label = rights["license"]
    check(
        label in LICENSES
        and label
        == f["License"]
        == project["License"]
        == e["project_license"]
        == e["file_license"],
        "license mismatch",
    )
    key = e["source_file_id"]
    tid = e["source_project_id"]
    check(
        re.fullmatch("[0-9]+", key) and re.fullmatch("[0-9]+", tid), "invalid upstream identifiers"
    )
    check(
        key == f["ID"]
        and tid == f["Thing ID"] == project["Thing ID"]
        and row["project_id"] == "thingiverse-" + tid,
        "project mismatch",
    )
    check(row["creator_credit"] == e["creator"] == project["Author"].strip(), "credit mismatch")
    check(
        row["source"] == e["source"] == "https://www.thingiverse.com/thing:" + tid,
        "source mismatch",
    )
    check(
        row["revision"] == e["dataset_revision"] == REVISION
        and e["download"] == f"{DATASET}/resolve/{REVISION}/raw_meshes/{key}.stl",
        "unpinned archive",
    )
    check(row["sha256"] == archive["lfs"]["oid"] == e["source_sha256"], "original hash mismatch")


def screen(prior, new, fp, signatures):
    check(prior and new and not prior.keys() & new.keys(), "missing data or overlapping IDs")
    rows = prior | new
    check(rows.keys() == fp.keys() == signatures.keys(), "incomplete comparison")
    # Historical subsets may lack some ancestors. Incoming originals have no parents.
    linked = {
        k: dict(r, parent_asset_ids=[v for v in r["parent_asset_ids"] if v in rows])
        for k, r in rows.items()
    }
    groups, _ = profile_examples_module.groups(linked, fp, signatures, {})
    blocked = {groups[k] for k in prior}
    creators = {
        (field, r[field].strip().casefold())
        for r in prior.values()
        for field in ("creator_id", "creator_credit")
    }
    blocked.update(
        groups[k]
        for k, r in new.items()
        if any(
            (field, r[field].strip().casefold()) in creators
            for field in ("creator_id", "creator_credit")
        )
    )
    keep = []
    used = set()
    for k in sorted(new):
        if groups[k] not in blocked and fp[k] not in used:
            keep.append(k)
            used.add(fp[k])
    return keep, groups


def prepare(root, protected, output):
    check(not output.exists(), "choose a fresh output")
    prior, fp, sig = {}, {}, {}
    for entry, raw in transfer_module.records(protected):
        k = entry["asset_id"]
        prior[k] = entry["provenance"]
        fp[k] = entry["mesh"]["normalized_sha256"]
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            sig[k] = describe(arrays["points_mm"])
    rows = sources_module.inventory(root / "inventory.jsonl")
    evidence = json.loads(
        sources_module.blob(root, "historical-evidence.json", sources_module.LIMIT),
        object_pairs_hook=sources_module.unique,
    )
    check(not prior.keys() & rows.keys(), "duplicate prior asset")
    for k, row in rows.items():
        permission(row, evidence[k])
        tri = profile_examples_module.triangles(root, row)
        meta, arrays = targets(tri)
        fp[k] = meta["normalized_sha256"]
        sig[k] = describe(arrays["points_mm"])
    keep, groups = screen(prior, rows, fp, sig)
    check(len(keep) >= 2, "too few independent training inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "train"
        stage.mkdir(mode=0o700)
        data = loft_examples_module.collect(keep, dict.fromkeys(keep, root), rows, True, map)
        check(all(np.isfinite(v).all() for v in data.values()), "nonfinite observations")
        path = stage / "train.npz"
        np.savez_compressed(path, **data)
        manifest = dict(
            schema="formacad.private.thingi.training.v1",
            repository=REPOSITORY,
            code_revision=CODE_REVISION,
            dataset=DATASET,
            revision=REVISION,
            protected_count=len(prior),
            protected_indexes=[
                sources_module.digest((r / "index.jsonl").read_bytes()) for r in protected
            ],
            training_sha256=sources_module.digest(path.read_bytes()),
            ids=keep,
            excluded=sorted(rows.keys() - set(keep)),
            groups={k: groups[k] for k in keep},
            provenance={k: rows[k] for k in keep},
            archive={k: evidence[k] for k in keep},
            scope="Private geometry training only. Historical license versions unspecified. Keep attribution. Labels are synthetic surface statistics. No native feature history.",
        )
        sources_module.write(stage / "manifest.json", manifest)
        stage.rename(output)
    return len(keep)


def load(folder):
    m = loft_examples_module.read(folder / "manifest.json")
    check(
        m["schema"] == "formacad.private.thingi.training.v1"
        and len(set(m["ids"])) == len(m["ids"]) >= 2,
        "invalid training manifest",
    )
    for k in m["ids"]:
        permission(m["provenance"][k], m["archive"][k])
    raw = (folder / "train.npz").read_bytes()
    check(sources_module.digest(raw) == m["training_sha256"], "changed training arrays")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        x, y = z["stats"], z["labels"]
    check(
        x.shape == (len(m["ids"]), profile_learning_module.POSES, 2, 52)
        and y.shape == (len(x), 52)
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "invalid training arrays",
    )
    return x, y


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    os.umask(0o077)
    print("Training records", prepare(**vars(parser.parse_args())))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "learn18_data": "profile_examples_module",
        "o": "sources_module",
        "transfer18": "transfer_module",
        "unified19_data": "loft_examples_module",
    },
)
