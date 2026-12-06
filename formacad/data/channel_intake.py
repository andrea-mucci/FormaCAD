"""Freeze a separate, private, reviewed Thingi10K ShareAlike geometry cohort."""

import formacad.solvers.transfer as transfer_module
import argparse
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

import formacad.data.solid_catalog as solid_catalog_module
import formacad.data.mesh_catalog as mesh_catalog_module
import formacad.data.source_intake as source_intake_module
import formacad.data.topology_intake as topology_intake_module
import formacad.data.sources as sources_module
import formacad.data.mesh_io as mesh_io_module
import formacad.data.thingiverse as thingiverse_module
from formacad.data.mesh_io import check

LICENSE = "Creative Commons - Attribution - Share Alike"
ROLES = {"training": "train", "evaluation_only": "test"}
NOTICE = (
    "Thingi10K by Qingnan Zhou and Alec Jacobson. Private use only. "
    "Retain creator credits and change notices. Archive license version unspecified. "
    "Verify original terms, attribution and ShareAlike obligations before any distribution. "
    "Keep derived weights private."
)


def metadata(review, role):
    check(role in ROLES and review["role"] == role, "wrong role")
    check(review["approved"] is True and review["rights_checked"] is True, "unreviewed")
    f, project = review["file"], review["project"]
    k, t = f["ID"], f["Thing ID"]
    check(all(re.fullmatch("[1-9][0-9]{0,15}", v) for v in (k, t)), "invalid ID")
    check(
        project["Thing ID"] == t and f["License"] == project["License"] == LICENSE,
        "project or license mismatch",
    )
    url = f"{thingiverse_module.DATASET}/resolve/{thingiverse_module.REVISION}/raw_meshes/{k}.stl"
    check(
        review["revision"] == thingiverse_module.REVISION and review["download"] == url,
        "unpinned source",
    )
    creator = sources_module.text(project["Author"]).strip()
    check(
        source_intake_module.credit(creator) and isinstance(review["aliases"], list),
        "invalid creator or aliases",
    )
    title = sources_module.text(project["Name"]).strip()
    sha = review["lfs"]["oid"]
    check(
        re.fullmatch("[a-f0-9]{64}", sha)
        and type(review["lfs"]["size"]) is int
        and 0 < review["lfs"]["size"] <= sources_module.LIMIT,
        "invalid LFS record",
    )
    key = "thingi-" + k
    family = sources_module.ident(review["family"])
    rights = dict(
        license=LICENSE,
        license_url="https://creativecommons.org/licenses/",
        license_version="unspecified in archive",
        evidence_id=key,
        acquisition="allow",
        local_training="allow",
        local_evaluation="allow",
        commercial_use="unknown",
        redistribution="deny",
        weight_release="deny",
        share_alike=True,
    )
    row = dict(
        schema=sources_module.SCHEMA,
        asset_id=key,
        project_id="thingiverse-" + t,
        project_title=title,
        family_id=family,
        component_id=key,
        creator_id="thingiverse-"
        + sources_module.digest(source_intake_module.credit(creator).encode())[:24],
        creator_credit=creator,
        source="https://www.thingiverse.com/thing:" + t,
        revision=thingiverse_module.REVISION,
        retrieved_utc=review["retrieved_utc"],
        parent_asset_ids=[],
        path="mesh/" + key + ".stl",
        sha256=sha,
        units="mm",
        unit_evidence="Unitless STL. Millimetres assumed.",
        scale_verified=False,
        split=ROLES[role],
        status="reviewed",
        rights=rights,
        caption=None,
        intended_use=role,
        evidence=dict(
            download=url,
            source_sha256=sha,
            aliases=[sources_module.text(a) for a in review["aliases"]],
        ),
        changes="Original STL unchanged. Sampled geometric observations.",
    )
    sources_module.validate(row)
    return row


def candidate(root, key, role):
    sources_module.ident(key)
    evidence = sources_module.blob(root, key + ".json", 65536)
    review = json.loads(evidence, object_pairs_hook=sources_module.unique)
    row = metadata(review, role)
    check(row["asset_id"] == "thingi-" + key, "review filename mismatch")
    raw = sources_module.blob(root, key + ".stl", sources_module.LIMIT)
    check(
        len(raw) == review["lfs"]["size"] and sources_module.digest(raw) == row["sha256"],
        "changed source",
    )
    row["evidence"]["review_sha256"] = sources_module.digest(evidence)
    return row, raw, evidence


def describe(row, raw):
    meta, arrays = mesh_io_module.targets(mesh_io_module.read_mesh(raw, ".stl"))
    return signature(row, meta, arrays)


def signature(row, meta, arrays):
    tags = (
        source_intake_module.tags(row, meta["normalized_sha256"])
        | source_intake_module.identities(row)
        | solid_catalog_module.aliases(row)
    )
    return tags, source_intake_module.describe(arrays["points_mm"])


def admit(blocked, signatures, description):
    tags, sig = description
    check(not tags & blocked, "identity or exact duplicate")
    check(not source_intake_module.near(sig, signatures), "similar shape")
    blocked.update(tags)
    signatures.append(sig)


def credits(rows):
    lines = [NOTICE]
    for row in rows:
        lines.extend(
            [
                "",
                row["asset_id"],
                row["project_title"],
                row["creator_credit"],
                row["source"],
                row["evidence"]["download"],
                LICENSE,
                row["changes"],
            ]
        )
    return "\n".join(lines) + "\n"


def freeze(root, role, protected, output, workers=1):
    check(not output.exists(), "choose fresh output")
    blocked, signatures = topology_intake_module.exclusions(protected)
    return _publish(root, role, protected, output, blocked, signatures, workers)


def _publish(root, role, protected, output, blocked, signatures, workers):
    check(not output.exists(), "choose fresh output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        (stage / "mesh").mkdir(parents=True)
        (stage / "reviews").mkdir()
        rows = []
        rejected = {}

        def inspect(path):
            row, raw, evidence = candidate(root, path.stem, role)
            try:
                desc = describe(row, raw)
            except ValueError as exc:
                desc = str(exc)
            return path, row, raw, evidence, desc

        for path, row, raw, evidence, desc in mesh_catalog_module.ordered(
            inspect, sorted(root.glob("*.json")), workers
        ):
            if isinstance(desc, str):
                rejected[path.stem] = desc
                continue
            try:
                admit(blocked, signatures, desc)
            except ValueError as exc:
                rejected[path.stem] = str(exc)
                continue
            rows.append(row)
            (stage / row["path"]).write_bytes(raw)
            (stage / "reviews" / path.name).write_bytes(evidence)
        check(rows, "no eligible geometry")
        (stage / "CREDITS.txt").write_text(credits(rows))
        inventory = stage / "inventory.jsonl"
        inventory.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        sources_module.write(
            stage / "screening.json",
            dict(
                role=role,
                protected_indexes=[
                    sources_module.digest((d / "index.jsonl").read_bytes()) for d in protected
                ],
                rejected=rejected,
            ),
        )
        sources_module.build(inventory, stage / "bounded", creator_holdout=True)
        summary = json.loads((stage / "bounded/summary.json").read_text())
        check(summary["accepted"] == len(rows), "incomplete release")
        stage.rename(output)
    return len(rows)


def verify(root, role, protected):
    """Rebuild admitted observations and repeat split checks against the supplied history."""
    audit = json.loads(
        sources_module.blob(root, "screening.json", sources_module.LIMIT),
        object_pairs_hook=sources_module.unique,
    )
    hashes = [sources_module.digest((d / "index.jsonl").read_bytes()) for d in protected]
    check(
        audit["role"] == role and hashes == audit["protected_indexes"],
        "changed role or protection set",
    )
    blocked, signatures = topology_intake_module.exclusions(protected)
    rows = sources_module.inventory(root / "inventory.jsonl")
    check(
        sources_module.blob(root, "CREDITS.txt", sources_module.LIMIT)
        == credits(rows.values()).encode(),
        "changed credits",
    )
    bounded = root / "bounded"
    summary = json.loads(
        sources_module.blob(bounded, "summary.json", sources_module.LIMIT),
        object_pairs_hook=sources_module.unique,
    )
    check(
        rows and summary["inventory_sha256"] == sources_module.digest_lines(rows),
        "changed inventory",
    )
    for item, observations in transfer_module.records([bounded]):
        key = item["asset_id"]
        check(key in rows, "unexpected asset")
        evidence = sources_module.blob(
            root, "reviews/" + key.removeprefix("thingi-") + ".json", 65536
        )
        review = json.loads(evidence, object_pairs_hook=sources_module.unique)
        row = metadata(review, role)
        row["evidence"]["review_sha256"] = sources_module.digest(evidence)
        check(row == rows.pop(key) == item["provenance"], "changed provenance")
        raw = sources_module.asset(root, row, sources_module.LIMIT)
        check(len(raw) == review["lfs"]["size"], "changed source length")
        meta, arrays = mesh_io_module.targets(mesh_io_module.read_mesh(raw, ".stl"))
        check(meta == item["mesh"], "changed mesh statistics")
        with np.load(io.BytesIO(observations), allow_pickle=False) as actual:
            check(
                set(actual) == set(arrays)
                and all(np.array_equal(actual[k], a, equal_nan=True) for k, a in arrays.items()),
                "changed observations",
            )
        admit(blocked, signatures, signature(row, meta, arrays))
    check(not rows, "missing observations")
    return summary["accepted"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    print(freeze(**vars(args)))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "catalog26": "solid_catalog_module",
        "catalog27": "mesh_catalog_module",
        "intake22": "source_intake_module",
        "intake24": "topology_intake_module",
        "o": "sources_module",
        "mesh": "mesh_io_module",
        "source": "thingiverse_module",
    },
)
