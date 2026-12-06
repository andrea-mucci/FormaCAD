"""Freeze a separate, private, reviewed Thingi10K ShareAlike geometry cohort."""

import argparse
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from . import catalog26, catalog27, intake22, intake24, organic16 as o, organic16_mesh as mesh
from . import thingi_source as source
from .organic16_mesh import check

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
    url = f"{source.DATASET}/resolve/{source.REVISION}/raw_meshes/{k}.stl"
    check(review["revision"] == source.REVISION and review["download"] == url, "unpinned source")
    creator = o.text(project["Author"]).strip()
    check(
        intake22.credit(creator) and isinstance(review["aliases"], list),
        "invalid creator or aliases",
    )
    title = o.text(project["Name"]).strip()
    sha = review["lfs"]["oid"]
    check(
        re.fullmatch("[a-f0-9]{64}", sha)
        and type(review["lfs"]["size"]) is int
        and 0 < review["lfs"]["size"] <= o.LIMIT,
        "invalid LFS record",
    )
    key = "thingi-" + k
    family = o.ident(review["family"])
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
        schema=o.SCHEMA,
        asset_id=key,
        project_id="thingiverse-" + t,
        project_title=title,
        family_id=family,
        component_id=key,
        creator_id="thingiverse-" + o.digest(intake22.credit(creator).encode())[:24],
        creator_credit=creator,
        source="https://www.thingiverse.com/thing:" + t,
        revision=source.REVISION,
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
            download=url, source_sha256=sha, aliases=[o.text(a) for a in review["aliases"]]
        ),
        changes="Original STL unchanged. Sampled geometric observations.",
    )
    o.validate(row)
    return row


def candidate(root, key, role):
    o.ident(key)
    evidence = o.blob(root, key + ".json", 65536)
    review = json.loads(evidence, object_pairs_hook=o.unique)
    row = metadata(review, role)
    check(row["asset_id"] == "thingi-" + key, "review filename mismatch")
    raw = o.blob(root, key + ".stl", o.LIMIT)
    check(len(raw) == review["lfs"]["size"] and o.digest(raw) == row["sha256"], "changed source")
    row["evidence"]["review_sha256"] = o.digest(evidence)
    return row, raw, evidence


def describe(row, raw):
    meta, arrays = mesh.targets(mesh.read_mesh(raw, ".stl"))
    return signature(row, meta, arrays)


def signature(row, meta, arrays):
    tags = (
        intake22.tags(row, meta["normalized_sha256"])
        | intake22.identities(row)
        | catalog26.aliases(row)
    )
    return tags, intake22.describe(arrays["points_mm"])


def admit(blocked, signatures, description):
    tags, sig = description
    check(not tags & blocked, "identity or exact duplicate")
    check(not intake22.near(sig, signatures), "similar shape")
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
    blocked, signatures = intake24.exclusions(protected)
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

        for path, row, raw, evidence, desc in catalog27.ordered(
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
        o.write(
            stage / "screening.json",
            dict(
                role=role,
                protected_indexes=[o.digest((d / "index.jsonl").read_bytes()) for d in protected],
                rejected=rejected,
            ),
        )
        o.build(inventory, stage / "bounded", creator_holdout=True)
        summary = json.loads((stage / "bounded/summary.json").read_text())
        check(summary["accepted"] == len(rows), "incomplete release")
        stage.rename(output)
    return len(rows)


def verify(root, role, protected):
    """Rebuild admitted observations and repeat split checks against the supplied history."""
    audit = json.loads(o.blob(root, "screening.json", o.LIMIT), object_pairs_hook=o.unique)
    hashes = [o.digest((d / "index.jsonl").read_bytes()) for d in protected]
    check(
        audit["role"] == role and hashes == audit["protected_indexes"],
        "changed role or protection set",
    )
    blocked, signatures = intake24.exclusions(protected)
    rows = o.inventory(root / "inventory.jsonl")
    check(
        o.blob(root, "CREDITS.txt", o.LIMIT) == credits(rows.values()).encode(), "changed credits"
    )
    bounded = root / "bounded"
    summary = json.loads(o.blob(bounded, "summary.json", o.LIMIT), object_pairs_hook=o.unique)
    check(rows and summary["inventory_sha256"] == o.digest_lines(rows), "changed inventory")
    for item, observations in intake22.transfer18.records([bounded]):
        key = item["asset_id"]
        check(key in rows, "unexpected asset")
        evidence = o.blob(root, "reviews/" + key.removeprefix("thingi-") + ".json", 65536)
        review = json.loads(evidence, object_pairs_hook=o.unique)
        row = metadata(review, role)
        row["evidence"]["review_sha256"] = o.digest(evidence)
        check(row == rows.pop(key) == item["provenance"], "changed provenance")
        raw = o.asset(root, row, o.LIMIT)
        check(len(raw) == review["lfs"]["size"], "changed source length")
        meta, arrays = mesh.targets(mesh.read_mesh(raw, ".stl"))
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
