"""Bind the notices surrounding each admitted mesh to its pinned Git revision."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re

from . import intake32, organic16 as o
from .organic16_mesh import check


_NOTICE = re.compile(
    r"^(?:licen[cs]e|copying|credits?|notice|authors?|copyright|attribution|readme|reuse)"
    r"(?:$|[. _-])",
    re.I,
)


def relevant(asset, paths):
    """Include ancestor notices, adjacent sidecars and package-level REUSE files."""
    parents = set(PurePosixPath(asset).parents)
    sidecar = (asset + ".license").casefold()
    for name in sorted(paths):
        path = PurePosixPath(name)
        lower = name.casefold()
        if (
            (path.parent in parents and _NOTICE.match(path.name))
            or lower in (sidecar, ".reuse/dep5")
            or lower.startswith("licenses/")
        ):
            yield name


def receipt(root, evidence, policy, role):
    """Supplement intake32.verify. This audit neither infers nor grants rights."""
    check(role in intake32.t.ROLES, "unknown role")
    reviews = root / "reviews"
    intake32.audit(reviews, evidence)
    inventory = o.blob(root, "inventory.jsonl", o.LIMIT)
    records = [json.loads(line, object_pairs_hook=o.unique) for line in inventory.splitlines()]
    check(
        records and len({r["asset_id"] for r in records}) == len(records), "empty or repeated asset"
    )
    check(
        {p.stem for p in reviews.glob("*.json")} == {r["asset_id"] for r in records},
        "review set mismatch",
    )
    trees, notices, assets = {}, {}, {}
    for row in records:
        key = o.ident(row["asset_id"])
        raw = o.blob(reviews, key + ".json", 65536)
        license_text = o.blob(reviews, key + ".license", 65536)
        mesh = o.blob(root, row["path"], o.LIMIT)
        check(
            intake32.metadata(raw, mesh, license_text, role, policy=policy) == row,
            "review does not match inventory",
        )
        review = json.loads(raw, object_pairs_hook=o.unique)
        repo = review["repo"]
        if repo not in trees:
            tree = json.loads(
                o.blob(evidence, repo + "/tree.json", o.LIMIT), object_pairs_hook=o.unique
            )
            trees[repo] = {e["path"]: e for e in tree["tree"] if e["type"] != "tree"}
            notices[repo] = {}
        entries = trees[repo]
        names = list(relevant(review["asset"]["path"], entries))
        check(review["license_entry"]["path"] in names, "missing license")
        for name in names:
            if name not in notices[repo]:
                data = o.blob(evidence, repo + "/" + name, o.LIMIT)
                intake32.git_blob(entries[name], data)
                notices[repo][name] = o.digest(data)
        assets[key] = dict(
            repo=repo,
            revision=row["revision"],
            review=o.digest(raw),
            notices=names,
        )
    return dict(
        schema="formacad.private.notices42.v1",
        role=role,
        inventory=o.digest(inventory),
        notices=notices,
        assets=assets,
        redistribution="deny",
        weight_release="deny",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "evidence", "policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--role", choices=intake32.t.ROLES, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    policy = json.loads(args.policy.read_bytes(), object_pairs_hook=o.unique)
    result = receipt(args.root, args.evidence, policy, args.role)
    data = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    if args.output:
        with args.output.open("xb") as f:
            f.write(data)
    else:
        check(args.verify_sha256 == o.digest(data), "changed notice receipt")
    print(o.digest(data))


if __name__ == "__main__":
    main()
