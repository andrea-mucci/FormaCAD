"""Freeze local nominal pad supervision from a separately reviewed, digest-pinned list."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import numpy as np

from formacad.data import opposing
from formacad.data.private_io import private_output, read_unique
from formacad.eval import real
from formacad.kernel import native_pad
from formacad.models.pad_length import readings


def require(ok):
    if not ok:
        raise ValueError("invalid native evidence")


def tokens(value):
    require(isinstance(value, str) and value.strip())
    text = real.normalized(value).strip("/")
    names = {text}
    match = re.search(
        r"(?:^|/)(?:github\.com|raw\.githubusercontent\.com)/([^/]+)(?:/([^/#?]+))?", text
    )
    if match:
        names.add(match[1])
        if match[2]:
            names.add(match[1] + "/" + match[2].removesuffix(".git"))
    return names


def reviewed(row, root):
    require(row["approved"] is True and isinstance(row["aliases"], list))
    require(re.fullmatch("[a-f0-9]{40}", row["revision"]))
    require(urlsplit(row["source_url"]).scheme == "https")
    require(isinstance(row["license"], str) and row["license"].strip())
    for field, digest in (("path", "sha256"), ("license_path", "license_sha256")):
        path = root / row[field]
        require(path.is_file() and not path.is_symlink() and path.stat().st_size > 0)
        require(real.file_hash(path) == row[digest])
    return set().union(
        *(
            tokens(x)
            for x in [
                row["creator"],
                row["project"],
                row["source_url"],
                row["sha256"],
                *row["aliases"],
            ]
        )
    )


def partition(records, protected, counts=None):
    """Connect aliases before exclusions or deduplication, even via rejected bridges."""
    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in records:
        keys = sorted(row["keys"])
        require(keys)
        root(keys[0])
        for key in keys[1:]:
            a, b = sorted((root(keys[0]), root(key)))
            parent[b] = a
    blocked = {root(k) for k in protected if k in parent}
    unique = {}
    for row in records:
        group = root(min(row["keys"]))
        if "profile" not in row:
            continue
        if group in blocked:
            if counts is not None:
                counts["protected_features"] += 1
            continue
        if counts is not None and row["profile"] in unique:
            counts["duplicate_profiles"] += 1
        unique.setdefault(row["profile"], dict(row, group=group))
    groups = sorted(
        {r["group"] for r in unique.values()}, key=lambda k: real.digest(("pad1:" + k).encode())
    )
    require(len(groups) >= 2)
    held = set(groups[: (len(groups) + 2) // 3])
    return [dict(r, split="test" if r["group"] in held else "train") for r in unique.values()]


def capture(recipe, seed):
    vertices, faces = native_pad.build(recipe).tessellate(0.01, 0.13)
    tri = np.asarray([point.toTuple() for point in vertices])[np.asarray(faces)]
    _, obs = opposing.capture_triangles(tri, seed)
    return {key: obs[key] for key in ("depth_mm", "mask", "negative_depth_mm", "negative_mask")}


def previous(review, manifest, digest):
    """Exclude the entire earlier cohort, including aliases on discarded duplicate files."""
    review, manifest = Path(review), Path(manifest)
    require(real.file_hash(manifest) == digest)
    release = read_unique(manifest)
    require(
        release["schema"] == "nominal-pad-v1" and real.file_hash(review) == release["source_digest"]
    )
    keys = {"profile:" + row["profile"] for row in release["cases"]}
    for row in read_unique(review):
        keys.add(row["sha256"])
        if row["approved"] is True:
            keys.update(reviewed(row, review.parent))
    return keys


def freeze(sources, approved_digest, index_list, standing, output, prior=()):
    payload = sources.read_bytes()
    require(sha256(payload).hexdigest() == approved_digest)
    rows = read_unique(sources)
    require(rows and sources.read_bytes() == payload)
    inventory, history = real.inventory(index_list)
    real.frozen(standing)
    require(history == read_unique(standing / "panel.json")["sources"])
    protected = set()
    for packet in prior or ():
        protected.update(previous(*packet))
    for item in inventory:
        for _, value in real.identity(item):
            if value:
                protected.update(tokens(value))
    private_output(output)
    counts = Counter(submitted=len(rows), protected_inventory=len(inventory))
    records, seen = [], set()
    for row in sorted(rows, key=lambda r: r["sha256"]):
        if row["approved"] is not True:
            protected.add(row["sha256"])
            counts["unapproved"] += 1
            continue
        keys = reviewed(row, sources.parent)
        records.append(dict(keys=keys))
        if row["sha256"] in seen:
            counts["duplicate_document"] += 1
            continue
        seen.add(row["sha256"])
        try:
            recipes, declared = native_pad.extract_with_counts(sources.parent / row["path"])
            counts["declared_pads"] += declared
            counts["unsupported_pads"] += declared - len(recipes)
        except Exception:
            counts["parse_failed"] += 1
            continue
        counts["documents_without_supported_pad"] += int(not recipes)
        counts["documents_with_supported_pad"] += int(bool(recipes))
        for recipe in recipes:
            require(recipe["source_sha256"] == row["sha256"])
            try:
                profile = native_pad.profile_key(recipe)
                native_pad.verify_edit(recipe)
            except Exception:
                counts["failed_geometry"] += 1
                continue
            counts["verified_features"] += 1
            records.append(dict(keys=keys | {"profile:" + profile}, profile=profile, recipe=recipe))
    cases = partition(records, protected, counts)
    counts["excluded_or_duplicate_features"] = counts["verified_features"] - len(cases)
    for row in cases:
        del row["keys"]
        seed = int(row["profile"][:8], 16)
        row["seed"] = seed
        try:
            obs = capture(row["recipe"], seed)
            readings(obs)
        except Exception:
            counts[row["split"] + "_capture_refused"] += 1
            row["capture"] = None
            continue
        path = output / (row["profile"] + ".npz")
        np.savez_compressed(path, **obs)
        row["capture"] = real.file_hash(path)
    for split in ("train", "test"):
        groups = Counter(r["group"] for r in cases if r["split"] == split)
        counts[split] = groups.total()
        counts[split + "_groups"] = len(groups)
        counts[split + "_largest_share"] = max(groups.values()) / groups.total()
        counts[split + "_effective_groups"] = groups.total() ** 2 / sum(
            v * v for v in groups.values()
        )
    real.write(
        output / "release.json",
        dict(
            schema="nominal-pad-v1",
            physical=False,
            source_digest=approved_digest,
            history=history,
            **({"prior": [packet[2] for packet in prior]} if prior else {}),
            counts=dict(counts),
            cases=cases,
        ),
    )
    return dict(counts)


def main():
    parser = real.Parser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("approved_digest")
    for name in ("index_list", "standing", "output"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--initial", action="store_true", help="First freeze or exact replay only")
    mode.add_argument(
        "--prior",
        action="append",
        nargs=3,
        metavar=("REVIEW", "MANIFEST", "DIGEST"),
        help="Repeat for every earlier private cohort",
    )
    try:
        args = parser.parse_args()
        del args.initial
        with real.quiet():
            result = freeze(**vars(args))
        print(json.dumps(result, sort_keys=True))
    except Exception:
        raise SystemExit(
            "Native release refused. Check private evidence and group separation."
        ) from None


if __name__ == "__main__":
    main()
