"""Freeze a private, publisher-separated collection of reviewed printer parts."""

import argparse
from hashlib import sha1
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import quote

import numpy as np

from . import intake29 as t, organic16 as o
from .organic16_mesh import check

# Exact license texts reviewed for this collection. A match alone cannot establish rights.
LICENSES = {
    "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986": "GPL-3.0",
    "c03cea027b4b40e4402fabd08557736727ec3d5bc54ad64ab6472de432198cad": "GPL-2.0",
}
PUBLISHERS = {"VoronDesign": "evaluation_only", "prusa3d": "training"}


def policy_tables(policy):
    """Additional exact, privately reviewed publisher assignments and license texts."""
    if policy is None:
        return PUBLISHERS, LICENSES
    check(isinstance(policy, dict) and policy.keys() == {"publishers", "licenses"}, "policy fields")
    publishers, licenses = policy["publishers"], policy["licenses"]
    check(
        isinstance(publishers, dict) and publishers and isinstance(licenses, dict), "policy tables"
    )
    combined = PUBLISHERS | publishers
    check(len({k.casefold() for k in combined}) == len(combined), "ambiguous publisher spelling")
    for owner, role in publishers.items():
        check(
            re.fullmatch("[A-Za-z0-9-]+", owner)
            and role in t.ROLES
            and PUBLISHERS.get(owner, role) == role,
            "invalid publisher assignment",
        )
    for digest, label in licenses.items():
        check(
            re.fullmatch("[a-f0-9]{64}", digest)
            and label in ("GPL-2.0", "GPL-3.0", "CC BY 4.0", "CC BY-SA 4.0", "MIT")
            and LICENSES.get(digest, label) == label,
            "invalid license assignment",
        )
    return combined, LICENSES | licenses


def tree_hash(entries, expected):
    """Rebuild Git's binary tree objects from a complete recursive GitHub listing."""
    directories = {"": []}
    seen = set()
    for entry in entries:
        path = entry["path"]
        check(
            path not in seen and all(s not in ("", ".", "..") for s in path.split("/")),
            "duplicate or unsafe tree entry",
        )
        seen.add(path)
        parent, _, leaf = path.rpartition("/")
        directory = entry["type"] == "tree"
        if directory:
            directories.setdefault(path, [])
        name = leaf.encode()
        mode = entry["mode"].lstrip("0").encode()
        check(
            directory == (mode == b"40000") and re.fullmatch("[a-f0-9]{40}", entry["sha"]),
            "invalid tree entry",
        )
        data = mode + b" " + name + b"\0" + bytes.fromhex(entry["sha"])
        directories.setdefault(parent, []).append((name + (b"/" if directory else b""), data))
    hashes = {"": expected, **{e["path"]: e["sha"] for e in entries if e["type"] == "tree"}}
    check(directories.keys() == hashes.keys(), "missing directory")
    for path, children in directories.items():
        raw = b"".join(data for _, data in sorted(children))
        check(
            sha1(f"tree {len(raw)}\0".encode() + raw).hexdigest() == hashes[path],
            "tree hash mismatch",
        )


def audit(reviews, evidence):
    """Bind review entries to cached commit metadata authenticated by the operator."""
    cache = {}
    for path in sorted(reviews.glob("*.json")):
        r = json.loads(o.blob(reviews, path.name, 65536), object_pairs_hook=o.unique)
        repo, rev = r["repo"], r["revision"]
        check(re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_-]+", repo), "repository")
        if repo not in cache:

            def read(name):
                return json.loads(
                    o.blob(evidence, repo + "/" + name + ".json", o.LIMIT),
                    object_pairs_hook=o.unique,
                )

            commit, tree = read("commit"), read("tree")
            check(
                commit["sha"] == rev
                and commit["html_url"] == f"https://github.com/{repo}/commit/{rev}"
                and tree["truncated"] is False,
                "unmatched commit or incomplete tree",
            )
            tree_hash(tree["tree"], commit["commit"]["tree"]["sha"])
            cache[repo] = (rev, {entry["path"]: entry for entry in tree["tree"]})
        pinned, entries = cache[repo]
        check(
            rev == pinned
            and all(entries.get(r[k]["path"]) == r[k] for k in ("asset", "license_entry")),
            "entry outside pinned tree",
        )

        if r["license_entry"]["path"] == "LICENSE-CCBYSA40":
            scope = o.blob(evidence, repo + "/README.md", o.LIMIT)
            check("README.md" in entries, "missing data license scope")
            git_blob(entries["README.md"], scope)
            check(o.digest(scope) == r.get("scope_sha256"), "changed data license scope")


def git_blob(entry, raw):
    digest = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    check(
        entry["type"] == "blob"
        and entry["mode"] == "100644"
        and len(raw) == entry["size"]
        and digest == entry["sha"],
        "Git blob mismatch",
    )
    return o.text(entry["path"])


def metadata(evidence, raw, license_text, role, *, policy=None):
    publishers, licenses = policy_tables(policy)
    r = json.loads(evidence, object_pairs_hook=o.unique)
    check(r["approved"] is True and r["rights_checked"] is True, "unreviewed")
    repo = r["repo"]
    check(re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_-]+", repo), "repository")
    owner = repo.split("/")[0]
    check(publishers.get(owner) == r["role"] == role and role in t.ROLES, "publisher role")
    rev = r["revision"]
    check(re.fullmatch("[a-f0-9]{40}", rev), "unpinned revision")
    if "lfs_pointer" in r:
        # Authenticate the literal Git blob first, then the resolved mesh.
        # Only the canonical single-object v1 format is supported. Never execute
        # a downloaded filter or follow a URL from a review.
        pointer = r["lfs_pointer"]
        expected = (
            "version https://git-lfs.github.com/spec/v1\n"
            f"oid sha256:{o.digest(raw)}\nsize {len(raw)}\n"
        )
        check(pointer == expected and 0 < len(raw) <= o.LIMIT, "Git LFS object mismatch")
        path = git_blob(r["asset"], expected.encode("ascii"))
    else:
        path = git_blob(r["asset"], raw)
    check(
        path.lower().endswith(".stl")
        and "\\" not in path
        and all(s not in ("", ".", "..") for s in path.split("/"))
        and r["sha256"] == o.digest(raw),
        "asset path or digest",
    )
    name = git_blob(r["license_entry"], license_text)
    label = licenses.get(o.digest(license_text))
    # Mixed code/data repositories require a separate review of the pinned
    # README. The scope decision applies only to the reviewed STL export.
    data_license = (
        name == "LICENSE-CCBYSA40"
        and policy is not None
        and label == "CC BY-SA 4.0"
        and r.get("data_license_checked") is True
        and isinstance(r.get("scope_sha256"), str)
        and re.fullmatch("[0-9a-f]{64}", r["scope_sha256"])
    )
    check(
        (name in ("LICENSE", "LICENSE.md", "license.txt", "LICENSE.txt") or data_license) and label,
        "unrecognized repository license",
    )
    check(isinstance(r["aliases"], list), "supply reviewed aliases")
    base = f"https://github.com/{repo}/blob/{rev}/"
    key = "git-" + o.digest((repo + "/" + path).encode())[:24]
    project = "github-" + repo.lower().replace("/", "-")
    publisher = "github-" + owner.lower()
    credit = owner + " and repository contributors"
    if policy is not None and "attribution" in r:
        credit += ". " + o.text(r["attribution"])
    row = dict(
        schema=o.SCHEMA,
        asset_id=key,
        project_id=project,
        project_title=repo,
        family_id=publisher,
        component_id=key,
        creator_id=publisher,
        creator_credit=credit,
        source=base + quote(path),
        revision=rev,
        retrieved_utc=r["retrieved_utc"],
        parent_asset_ids=[],
        path="mesh/" + key + ".stl",
        sha256=o.digest(raw),
        units="mm",
        unit_evidence="Unitless STL. Millimetres assumed.",
        scale_verified=False,
        split=t.ROLES[role],
        status="reviewed",
        intended_use=role,
        caption=None,
        changes="Original STL unchanged. Sampled points, normals and depth views.",
        rights=dict(
            license=label,
            license_url=base + name,
            evidence_id=key,
            acquisition="allow",
            local_training="allow",
            local_evaluation="allow",
            commercial_use="unknown",
            redistribution="deny",
            weight_release="deny",
        ),
        evidence=dict(
            review_sha256=o.digest(evidence),
            license_sha256=o.digest(license_text),
            source_sha256=o.digest(raw),
            aliases=[owner, *map(o.text, r["aliases"])],
        ),
    )
    if policy is not None:
        row["evidence"]["policy_sha256"] = o.digest(json.dumps(policy, sort_keys=True).encode())
    o.validate(row)
    return row


def candidate(root, key, role, *, policy=None):
    o.ident(key)
    review = o.blob(root, key + ".json", 65536)
    license_text = o.blob(root, key + ".license", 65536)
    raw = o.blob(root, key + ".stl", o.LIMIT)
    return metadata(review, raw, license_text, role, policy=policy), raw, review, license_text


def admit(row, description, prior, current, signatures):
    tags, sig = description
    check(not tags & prior, "historical identity or duplicate")
    # Publishers and their aliases may repeat inside one release only.
    unique = {"bytes", "normalized", "source", "id"}
    if row["split"] == "test":
        unique.add("project")
    t.admit(current, signatures, ({tag for tag in tags if tag[0] in unique}, sig))


def credits(rows):
    return "".join(
        "\n".join(
            [
                r["creator_credit"],
                r["source"],
                r["rights"]["license"],
                r["rights"]["license_url"],
                r["changes"],
            ]
        )
        + "\n\n"
        for r in rows
    )


def indexes(protected):
    return [o.digest((d / "index.jsonl").read_bytes()) for d in protected]


def freeze(root, role, protected, output, evidence, *, policy=None):
    audit(root, evidence)
    return _publish(root, role, protected, output, *t.intake24.exclusions(protected), policy=policy)


def _publish(root, role, protected, output, prior, signatures, *, policy=None):
    check(not output.exists(), "choose fresh output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        (stage / "mesh").mkdir(parents=True)
        (stage / "reviews").mkdir()
        rows, rejected, current = [], {}, set()
        for path in sorted(root.glob("*.json")):
            row, raw, review, license_text = candidate(root, path.stem, role, policy=policy)
            try:
                admit(row, t.describe(row, raw), prior, current, signatures)
            except ValueError as exc:
                rejected[path.stem] = str(exc)
                continue
            rows.append(row)
            key = row["asset_id"]
            (stage / row["path"]).write_bytes(raw)
            (stage / "reviews" / (key + ".json")).write_bytes(review)
            (stage / "reviews" / (key + ".license")).write_bytes(license_text)
        check(rows, "no eligible geometry")
        (stage / "CREDITS.txt").write_text(credits(rows))
        inventory = stage / "inventory.jsonl"
        inventory.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        o.write(
            stage / "screening.json",
            dict(role=role, protected_indexes=indexes(protected), rejected=rejected),
        )
        o.build(inventory, stage / "bounded", creator_holdout=True)
        check(
            json.loads((stage / "bounded/summary.json").read_text())["accepted"] == len(rows),
            "incomplete release",
        )
        stage.rename(output)
    return len(rows)


def verify(output, role, protected, evidence, *, policy=None):
    audit(output / "reviews", evidence)

    def read(name):
        return json.loads(o.blob(output, name, o.LIMIT), object_pairs_hook=o.unique)

    screen = read("screening.json")
    check(
        screen["role"] == role and screen["protected_indexes"] == indexes(protected),
        "changed role or history",
    )
    rows = o.inventory(output / "inventory.jsonl")
    summary = read("bounded/summary.json")
    check(summary["inventory_sha256"] == o.digest_lines(rows), "changed inventory")
    check(o.blob(output, "CREDITS.txt", o.LIMIT) == credits(rows.values()).encode(), "credits")
    prior, signatures = t.intake24.exclusions(protected)
    current = set()
    for item, observed in t.intake22.transfer18.records([output / "bounded"]):
        key = o.ident(item["asset_id"])
        raw = o.asset(output, rows[key], o.LIMIT)
        review = o.blob(output, "reviews/" + key + ".json", 65536)
        license_text = o.blob(output, "reviews/" + key + ".license", 65536)
        row = metadata(review, raw, license_text, role, policy=policy)
        check(
            row == rows.pop(key) == item["provenance"] and item["split"] == row["split"],
            "changed provenance",
        )
        meta, arrays = t.mesh.targets(t.mesh.read_mesh(raw, ".stl"))
        check(meta == item["mesh"], "changed geometry")
        with np.load(io.BytesIO(observed), allow_pickle=False) as actual:
            check(
                set(actual) == set(arrays)
                and all(np.array_equal(actual[k], a, equal_nan=True) for k, a in arrays.items()),
                "changed observations",
            )
        admit(row, t.signature(row, meta, arrays), prior, current, signatures)
    check(not rows, "missing observations")
    return summary["accepted"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--root", type=Path)
    action.add_argument("--verify", action="store_true")
    parser.add_argument("--role", choices=t.ROLES, required=True)
    parser.add_argument("--protected", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument(
        "--policy", type=Path, help="private reviewed publisher and license assignments"
    )
    args = parser.parse_args()
    policy = (
        json.loads(args.policy.read_bytes(), object_pairs_hook=o.unique) if args.policy else None
    )
    os.umask(0o077)
    if args.verify:
        print(verify(args.output, args.role, args.protected, args.evidence, policy=policy))
    else:
        print(
            freeze(args.root, args.role, args.protected, args.output, args.evidence, policy=policy)
        )


if __name__ == "__main__":
    main()
