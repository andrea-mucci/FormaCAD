"""Permission checks and grouped development holdout for local geometry fitting."""

import json
from pathlib import Path

import numpy as np

import formacad.data.sources as sources_module
from formacad.data.mesh_io import inspect
from formacad.kernel.profile_geometry import describe, normalize, sample

check = sources_module.check


def read_release(root):
    """Recheck mesh sources. Never deserialize external arrays or use captions as features."""
    rows = sources_module.inventory(root / "inventory.jsonl")
    summary = json.loads(
        sources_module.blob(root / "bounded", "summary.json", sources_module.LIMIT),
        object_pairs_hook=sources_module.unique,
    )
    check(summary["inventory_sha256"] == sources_module.digest_lines(rows), "stale inventory")
    errors = {}
    sources_module.lineage(rows, errors)
    check(not errors, "invalid lineage")
    for row in rows.values():
        sources_module.validate(row)
        check(row["split"] == "train", "only development train pools are eligible")
        check(row.get("intended_use") != "evaluation_only", "evaluation-only release")
        check(row["rights"]["license"] in ("CC0 1.0", "CC BY 4.0"), "unsupported mesh license")
        check(
            not any(x in row["source"].lower() for x in ("printables.com", "grabcad.com")),
            "excluded source",
        )
    index = {}
    for line in sources_module.blob(
        root / "bounded", "index.jsonl", sources_module.LIMIT
    ).splitlines():
        item = json.loads(line, object_pairs_hook=sources_module.unique)
        key = item["asset_id"]
        check(key not in index and rows.get(key) == item["provenance"], "index provenance mismatch")
        index[key] = item["mesh"]["normalized_sha256"]
    check(len(index) == summary["accepted"], "incomplete index")
    for key in index:
        check(set(rows[key]["parent_asset_ids"]) <= index.keys(), "unavailable parent")
    return rows, index


def triangles(root, row):
    sources_module.validate(row)
    raw = sources_module.asset(root, row, sources_module.LIMIT)
    return (
        sources_module.read_mesh(raw, Path(row["path"]).suffix.lower())
        * sources_module.UNITS[row["units"]]
    )


def signature(job):
    root, row, fp = job
    tri = triangles(root, row)
    meta, _, _ = inspect(tri)
    check(fp == meta["normalized_sha256"], "stale normalized geometry")
    return describe(sample(normalize(tri), np.random.default_rng(18), 8192)[:, :3])


def inspect_all(roots, mapper=map):
    records, paths, fingerprints, signatures = {}, {}, {}, {}
    for root in roots:
        rows, index = read_release(root)
        check(not records.keys() & rows.keys(), "duplicate asset IDs")
        records.update(rows)
        jobs = [(root, rows[key], fp) for key, fp in index.items()]
        for key, sig in zip(index, mapper(signature, jobs), strict=True):
            paths[key] = root
            fingerprints[key] = index[key]
            signatures[key] = sig
    return records, paths, fingerprints, signatures


def groups(rows, fingerprints, signatures, families):
    """Include quarantined rows as lineage bridges. Similarity is a conservative heuristic."""
    check(families.keys() <= rows.keys(), "unknown family override")
    parents = {k: k for k in rows}

    def root(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    def join(a, b):
        a, b = root(a), root(b)
        parents[max(a, b)] = min(a, b)

    tags = {}
    for k, r in rows.items():
        for p in r["parent_asset_ids"]:
            join(k, p)
        values = [(field, r[field]) for field in ("project_id", "family_id", "sha256")]
        values.append(("source", r["source"]))
        if k in families:
            values.append(("family_id", sources_module.ident(families[k])))
        if k in fingerprints:
            values.append(("normalized", fingerprints[k]))
        for tag in values:
            join(k, tags.setdefault(tag, k))
    # Compare covariance, radial and pair-distance quantiles. The final two tests
    # constrain relative thickness and principal-coordinate distributions.
    similar = []
    for i, a in enumerate(sorted(signatures)):
        for b in sorted(signatures)[:i]:
            x, y = signatures[a], signatures[b]
            delta = np.abs(x - y)
            if (
                np.max(delta[:3] / np.maximum(0.03, (x[:3] + y[:3]) / 2)) < 0.08
                and np.mean(delta[3:17]) < 0.035
                and np.mean(delta[17:38]) < 0.035
            ):
                join(a, b)
                similar.append([a, b])
    return {k: root(k) for k in rows}, similar


def split(rows, fingerprints, signatures, families, prior):
    group, similar = groups(rows, fingerprints, signatures, families)
    locked = {group[k] for k in prior}
    unique = {}
    for k in sorted(fingerprints):
        unique.setdefault(fingerprints[k], k)
    reps = sorted(unique.values())
    candidates = sorted(
        {group[k] for k in reps} - locked, key=lambda k: sources_module.digest(("18:" + k).encode())
    )
    check(len(candidates) >= 2, "need at least two new independent groups")
    held = set(candidates[: max(1, len(candidates) // 2)])
    train = [k for k in reps if group[k] not in held]
    test = [k for k in reps if group[k] in held]
    check(len(train) >= 2 and len(test) >= 2, "insufficient train or holdout")

    def creators(keys):
        return {rows[k]["creator_id"] for k in keys}

    def credits(keys):
        # Some catalogs store a comma-separated team followed by " via <publisher>".
        # Keep other credit strings intact to avoid splitting organization names.
        result = set()
        for k in keys:
            label = rows[k].get("creator_credit", rows[k]["creator_id"])
            names, sep, _ = label.partition(" via ")
            result.update(
                name.strip().casefold() for name in (names.split(",") if sep else [label])
            )
        return result

    return dict(
        credit_overlap=sorted(credits(train) & credits(test)),
        train=train,
        holdout=test,
        group=group,
        similar=similar,
        coarse_families=families,
        locked_groups=sorted(locked),
        held_groups=sorted(held),
        creator_overlap=sorted(creators(train) & creators(test)),
        normalized=fingerprints,
        aliases=len(fingerprints) - len(reps),
        accepted={k: rows[k] for k in fingerprints},
    )


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(globals(), {"o": "sources_module"})
