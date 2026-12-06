"""Bind the notices surrounding each admitted mesh to its pinned Git revision."""

import formacad.data.channel_intake as channel_intake_module
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re

import formacad.data.hull_intake as hull_intake_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check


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
    check(role in channel_intake_module.ROLES, "unknown role")
    reviews = root / "reviews"
    hull_intake_module.audit(reviews, evidence)
    inventory = sources_module.blob(root, "inventory.jsonl", sources_module.LIMIT)
    records = [
        json.loads(line, object_pairs_hook=sources_module.unique) for line in inventory.splitlines()
    ]
    check(
        records and len({r["asset_id"] for r in records}) == len(records), "empty or repeated asset"
    )
    check(
        {p.stem for p in reviews.glob("*.json")} == {r["asset_id"] for r in records},
        "review set mismatch",
    )
    trees, notices, assets = {}, {}, {}
    for row in records:
        key = sources_module.ident(row["asset_id"])
        raw = sources_module.blob(reviews, key + ".json", 65536)
        license_text = sources_module.blob(reviews, key + ".license", 65536)
        mesh = sources_module.blob(root, row["path"], sources_module.LIMIT)
        check(
            hull_intake_module.metadata(raw, mesh, license_text, role, policy=policy) == row,
            "review does not match inventory",
        )
        review = json.loads(raw, object_pairs_hook=sources_module.unique)
        repo = review["repo"]
        if repo not in trees:
            tree = json.loads(
                sources_module.blob(evidence, repo + "/tree.json", sources_module.LIMIT),
                object_pairs_hook=sources_module.unique,
            )
            trees[repo] = {e["path"]: e for e in tree["tree"] if e["type"] != "tree"}
            notices[repo] = {}
        entries = trees[repo]
        names = list(relevant(review["asset"]["path"], entries))
        check(review["license_entry"]["path"] in names, "missing license")
        for name in names:
            if name not in notices[repo]:
                data = sources_module.blob(evidence, repo + "/" + name, sources_module.LIMIT)
                hull_intake_module.git_blob(entries[name], data)
                notices[repo][name] = sources_module.digest(data)
        assets[key] = dict(
            repo=repo,
            revision=row["revision"],
            review=sources_module.digest(raw),
            notices=names,
        )
    return dict(
        schema="formacad.private.notices42.v1",
        role=role,
        inventory=sources_module.digest(inventory),
        notices=notices,
        assets=assets,
        redistribution="deny",
        weight_release="deny",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "evidence", "policy"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--role", choices=channel_intake_module.ROLES, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--verify-sha256")
    args = parser.parse_args()
    os.umask(0o077)
    policy = json.loads(args.policy.read_bytes(), object_pairs_hook=sources_module.unique)
    result = receipt(args.root, args.evidence, policy, args.role)
    data = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    if args.output:
        with args.output.open("xb") as f:
            f.write(data)
    else:
        check(args.verify_sha256 == sources_module.digest(data), "changed notice receipt")
    print(sources_module.digest(data))


if __name__ == "__main__":
    main()


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(), {"intake32": "hull_intake_module", "o": "sources_module"}
)
