"""Build a private, offline surface dataset from a reviewed local JSONL inventory."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from formacad.data.mesh_io import BINARY_LIMIT, MAX_FACES, check, read_mesh, targets

SCHEMA = "formacad.organic.v1"
UNITS = {"mm": 1, "cm": 10, "m": 1000, "in": 25.4}
SPLITS = ("train", "validation", "test")
LIMIT = 32 * 1024 * 1024


def ident(s):
    check(
        isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", s),
        "unsafe or missing identifier",
    )
    return s


def text(s):
    check(isinstance(s, str) and 0 < len(s.strip()) <= 4096, "missing or invalid provenance")
    return s


def digest(b):
    return sha256(b).hexdigest()


def blob(root, name, limit):
    """Open ordinary files beneath the manifest, refusing symlinks at every level."""
    check(isinstance(name, str) and name and "\\" not in name, "unsafe local path")
    parts = name.split("/")
    check(
        len(parts) <= 16 and all(p not in ("", ".", "..") and "\0" not in p for p in parts),
        "unsafe local path",
    )
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for i, part in enumerate(parts):
            flags = os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK
            if i + 1 < len(parts):
                flags |= os.O_DIRECTORY
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        check(
            stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit,
            "invalid local file size or type",
        )
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(limit + 1)
        check(0 < len(raw) <= limit, "invalid local file size")
        return raw
    except OSError:
        raise ValueError("missing or unsafe local file") from None
    finally:
        os.close(fd)


def authorize(record):
    # No asset is touched until its acquisition and training decisions pass.
    check(record.get("status") == "reviewed", "pending review")
    rights = record.get("rights")
    check(
        isinstance(rights, dict)
        and rights.get("acquisition") == "allow"
        and rights.get("local_training") == "allow",
        "permission withheld or unknown",
    )
    text(rights.get("license"))
    ident(rights.get("evidence_id"))
    for k in ("commercial_use", "redistribution", "weight_release"):
        check(rights.get(k) in ("allow", "deny", "unknown"), "missing separate rights decision")
    check(re.fullmatch("[0-9a-f]{64}", text(record.get("sha256"))), "invalid digest")


def asset(root, r, limit):
    raw = blob(root, r.get("path"), limit)
    check(digest(raw) == r["sha256"], "content digest mismatch")
    return raw


def validate(r):
    check(r.get("schema") == SCHEMA, "unknown schema")
    authorize(r)
    ident(r.get("project_id"))
    ident(r.get("family_id"))
    ident(r.get("component_id"))
    ident(r.get("creator_id"))
    for k in ("creator_credit", "source", "revision", "unit_evidence"):
        text(r.get(k))
    try:
        stamp = datetime.fromisoformat(text(r.get("retrieved_utc")))
        check(
            stamp.utcoffset() is not None and stamp.utcoffset().total_seconds() == 0,
            "expected UTC timestamp",
        )
    except ValueError:
        raise ValueError("invalid UTC timestamp") from None
    check(r.get("units") in tuple(UNITS), "missing or unsupported physical units")
    check(r.get("split") in SPLITS, "missing or invalid split")
    if r.get("caption") is not None:
        c = r["caption"]
        check(
            isinstance(c, dict) and c.get("origin") in ("human", "synthetic"),
            "invalid caption origin",
        )
        authorize(c)
        text(c.get("source"))
        text(c.get("creator_credit"))
        ident(c.get("creator_id"))


def unique(keys):
    out = {}
    for k, v in keys:
        check(k not in out, "duplicate JSON key")
        out[k] = v
    return out


def inventory(path):
    rows = {}
    with path.open("rb") as stream:
        while line := stream.readline(65537):
            check(len(line) <= 65536 and len(rows) < 10000, "inventory limit")
            r = json.loads(line, object_pairs_hook=unique)
            check(isinstance(r, dict), "expected object")
            key = ident(r.get("asset_id"))
            check(key not in rows, "duplicate asset ID")
            parents = r.get("parent_asset_ids")
            check(
                isinstance(parents, list) and len(parents) <= 64, "missing or excessive parent list"
            )
            check(len(set(map(ident, parents))) == len(parents), "duplicate parent")
            rows[key] = r
    check(rows, "empty inventory")
    return rows


def lineage(rows, errors):
    """Topological order. Cycles and anything depending on them cannot enter."""
    children = {k: [] for k in rows}
    degrees = {}
    for k, r in rows.items():
        degrees[k] = 0
        for parent in r["parent_asset_ids"]:
            if parent not in rows:
                errors.setdefault(k, "missing parent")
            else:
                degrees[k] += 1
                children[parent].append(k)
    order = [k for k in sorted(rows) if degrees[k] == 0]
    for k in order:
        for child in children[k]:
            degrees[child] -= 1
            if not degrees[child]:
                order.append(child)
    for k, n in degrees.items():
        if n:
            errors.setdefault(k, "cyclic ancestry")
    return order


def isolate(rows, metadata, errors, creator_holdout):
    """Reject whole connected components spanning splits. Never silently reassign."""
    parent = {k: k for k in rows}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    seen = {}
    for k, r in rows.items():
        for other in r["parent_asset_ids"]:
            if other in rows:
                parent[root(k)] = root(other)
        tags = {field: r.get(field) for field in ("project_id", "family_id", "sha256")}
        caption = r.get("caption")
        if isinstance(caption, dict):
            tags["caption"] = caption.get("sha256")
        if creator_holdout:
            creators = [r.get("creator_id")]
            if isinstance(caption, dict):
                creators.append(caption.get("creator_id"))
            for author in creators:
                if isinstance(author, str) and author:
                    other = seen.setdefault(("creator", author), k)
                    parent[root(k)] = root(other)
        tags["normalized"] = metadata.get(k, {}).get("normalized_sha256")
        for name, value in tags.items():
            if isinstance(value, str) and value:
                other = seen.setdefault((name, value), k)
                parent[root(k)] = root(other)
    groups = {}
    for k, r in rows.items():
        if r.get("split") in SPLITS:
            groups.setdefault(root(k), set()).add(r["split"])
    for k in rows:
        if len(groups.get(root(k), ())) > 1:
            errors.setdefault(k, "connected assets cross splits")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def preprocess(raw, suffix, scale, samples, path, binary_limit):
    n = int.from_bytes(raw[80:84], "little")
    if suffix == ".stl" and len(raw) == 84 + 50 * n and n > MAX_FACES:
        check(n <= binary_limit, "facet limit")
        worker = Path(__file__).with_name("mesh_io.py")
        try:
            run = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(worker),
                    str(path),
                    str(scale),
                    str(samples),
                    str(binary_limit),
                ],
                input=raw,
                capture_output=True,
                timeout=90,
                env=dict(
                    os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
                ),
            )
        except subprocess.TimeoutExpired:
            raise ValueError("large STL time limit") from None
        if run.returncode == 2:
            raise ValueError(run.stderr.decode(errors="replace").strip()[:256])
        check(run.returncode == 0, "large STL resource limit or worker failure")
        return json.loads(run.stdout)
    tri = read_mesh(raw, suffix) * scale
    meta, arrays = targets(tri, samples)
    np.savez_compressed(path, **arrays)
    return meta


def build(manifest, output, *, samples=2048, creator_holdout=False, binary_limit=MAX_FACES):
    check(
        type(binary_limit) is int and MAX_FACES <= binary_limit <= BINARY_LIMIT,
        "invalid binary STL limit",
    )
    manifest, output = Path(manifest), Path(output)
    check(type(samples) is int and 16 <= samples <= 65536, "sample count outside limits")
    rows = inventory(manifest)
    errors = {}
    order = lineage(rows, errors)
    # Contradictory decisions for the same bytes require human reconciliation.
    disputed = set()
    for row in rows.values():
        for record in (row, row.get("caption")):
            if isinstance(record, dict) and isinstance(record.get("sha256"), str):
                try:
                    authorize(record)
                except ValueError:
                    disputed.add(record["sha256"])
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    metadata = {}
    captions = {}
    with TemporaryDirectory(dir=output) as scratch:
        stage = Path(scratch)
        for k in order:
            r = rows[k]
            if k in errors:
                continue
            if any(a in errors for a in r["parent_asset_ids"]):
                errors[k] = "parent unavailable"
                continue
            try:
                validate(r)
                check(
                    r["sha256"] not in disputed
                    and (not r.get("caption") or r["caption"]["sha256"] not in disputed),
                    "conflicting permission records",
                )
                if c := r.get("caption"):
                    captions[k] = text(asset(manifest.parent, c, 16384).decode("utf8"))
                raw = asset(manifest.parent, r, LIMIT)
                metadata[k] = preprocess(
                    raw,
                    Path(r["path"]).suffix.lower(),
                    UNITS[r["units"]],
                    samples,
                    stage / (k + ".npz"),
                    binary_limit,
                )
            except ValueError as exc:
                errors[k] = (
                    str(exc) if not isinstance(exc, UnicodeError) else "invalid caption encoding"
                )
        isolate(rows, metadata, errors, creator_holdout)
        for k in order:
            if any(a in errors for a in rows[k]["parent_asset_ids"]):
                errors.setdefault(k, "parent unavailable")
        counts = dict.fromkeys(SPLITS, 0)
        with (output / "index.jsonl").open("x") as index:
            for k in sorted(rows):
                if k in errors:
                    continue
                r = rows[k]
                rel = Path(r["split"]) / (k + ".npz")
                target = output / rel
                target.parent.mkdir(exist_ok=True)
                (stage / rel.name).rename(target)
                counts[r["split"]] += 1
                item = dict(
                    asset_id=k,
                    split=r["split"],
                    file=rel.as_posix(),
                    sha256=digest(target.read_bytes()),
                    mesh=metadata[k],
                    caption=captions.get(k),
                    provenance=r,
                )
                index.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
    write(output / "quarantine.json", errors)
    report = dict(
        schema=SCHEMA,
        inventory_sha256=digest_lines(rows),
        assets=len(rows),
        accepted=sum(counts.values()),
        quarantined=len(errors),
        splits=counts,
        creator_holdout=creator_holdout,
        points=samples,
        binary_stl_limit=binary_limit,
        seed=16,
        numpy=np.__version__,
        scope="Local surface data only. Check remaining rights and physical suitability separately.",
    )
    write(output / "summary.json", report)
    return report


def digest_lines(rows):
    h = sha256()
    for k in sorted(rows):
        h.update(json.dumps(rows[k], sort_keys=True, allow_nan=False).encode() + b"\n")
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("manifest", type=Path)
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--samples", type=int, default=2048)
    b.add_argument(
        "--binary-stl-limit",
        type=int,
        default=MAX_FACES,
        help="Optional binary STL face ceiling, 150000 to 300000",
    )
    b.add_argument("--creator-holdout", action="store_true")
    d = sub.add_parser("demo")
    d.add_argument("--output", type=Path, required=True)
    e = sub.add_parser("benchmark")
    e.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.action == "build":
        result = build(
            args.manifest,
            args.output,
            samples=args.samples,
            creator_holdout=args.creator_holdout,
            binary_limit=args.binary_stl_limit,
        )
    else:
        from formacad.cli.source_demo import demo, benchmark

        if args.action == "demo":
            result = demo(args.output)
        else:
            result = benchmark()
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                write(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
