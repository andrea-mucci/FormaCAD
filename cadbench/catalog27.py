"""Stage reviewed downloads independently, then freeze one protected private training batch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import zipfile
import zlib

from . import catalog26 as old, intake24, organic16 as o
from .organic16_mesh import check

LIMIT = 64 * 1024**2
load = intake24.load


def validate(review):
    old.validate(review)
    check(review["role"] == "training", "training reviews only")


def checked(root, name, review):
    validate(review)
    raw = o.blob(root, name, LIMIT)
    check(o.digest(raw) == review["sha256"], "changed download")
    data = old.payload(raw, review, limit=LIMIT)
    suffix = Path(review["member"]).suffix.lower()
    check(suffix in (".stl", ".obj"), "select a surface mesh")
    return raw, data, suffix


def convert(data, suffix):
    worker = Path(__file__).with_name("catalog27_mesh.py").resolve()
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "input").write_bytes(data)
        try:
            status = subprocess.run(
                [sys.executable, "-I", str(worker), suffix],
                cwd=d,
                env=dict(
                    HOME=d,
                    TMPDIR=d,
                    PATH="/usr/bin:/bin",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    VTK_SMP_MAX_THREADS="1",
                    MKL_NUM_THREADS="1",
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=360,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("conversion timeout") from exc
        if status.returncode == -signal.SIGXCPU:
            raise ValueError("conversion CPU limit")
        if status.returncode:
            if (root / "refused").exists():
                raise ValueError(o.blob(root, "refused", 2048).decode())
            raise RuntimeError(f"converter failed ({status.returncode})")
        return o.blob(root, "derived.stl", o.LIMIT), json.loads(o.blob(root, "metrics.json", 16384))


def record(review, raw, derived):
    stats = review["conversion"]
    check(o.digest(derived) == review["derived_sha256"], "changed derived geometry")
    changes = "Float32 STL. Near-zero coordinates snapped. Winding checked and oriented outward. "
    changes += f"Faces {stats['before']['faces']} to {stats['after']['faces']}. "
    if stats["before"]["faces"] != stats["after"]["faces"]:
        changes += "VTK reduction with area, volume, extent and Euler checks. "
    changes += "Registered observations and section labels."
    row, data, files = old.manifest_record(review, raw, derived, changes, "web27-")
    if "reviewed_component" in review:
        row["evidence"]["reviewed_component"] = o.ident(review["reviewed_component"])
    return row, data, files


def component_group(row):
    """Require matching project, family and authorship for distinct named parts."""
    if row["asset_id"].startswith("web27-") and row["evidence"].get("reviewed_component"):
        return tuple(
            row[k] for k in ("project_id", "source", "family_id", "creator_id", "creator_credit")
        )
    return None


def verified(root, prefix, derived, *, replay=False):
    evidence = o.blob(root, prefix + "review.json", 16384)
    review = json.loads(evidence, object_pairs_hook=o.unique)
    check(json.dumps(review, sort_keys=True).encode() == evidence, "changed review bytes")
    raw, data, suffix = checked(root, prefix + "download", review)
    if replay:
        regenerated, metrics = convert(data, suffix)
        check(
            derived == regenerated and review["conversion"] == metrics, "conversion replay mismatch"
        )
    return record(review, raw, derived)


def verify(batch, prefix, row, raw, *, replay=False):
    expected, _, _ = verified(batch, prefix, raw, replay=replay)
    check(row == expected, "changed conversion or provenance")


def candidate(root, review):
    raw, data, suffix = checked(root, review["file"], review)
    derived, metrics = convert(data, suffix)
    review = dict(review, conversion=metrics, derived_sha256=o.digest(derived))
    return record(review, raw, derived)


def publish(output, item):
    row, derived, files = item
    key = row["asset_id"]
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as d:
        target = Path(d) / "item"
        target.mkdir()
        for name, value in files.items():
            (target / name).write_bytes(value)
        (target / "derived.stl").write_bytes(derived)
        if (output / key).exists():
            check(
                all(
                    o.blob(output, key + "/" + f.name, LIMIT) == f.read_bytes()
                    for f in target.iterdir()
                ),
                "same item with different review or geometry",
            )
        else:
            target.rename(output / key)
    return key


def stage_one(root, review, output):
    return publish(output, candidate(root, review))


def ordered(function, items, workers):
    # Bound active conversions and completed downloads in RAM. Keep publication
    # ordered so worker scheduling cannot select the winner of a duplicate.
    check(1 <= workers <= 4, "use one to four conversion workers")
    with ThreadPoolExecutor(workers) as pool:
        for group in batched(items, workers):
            yield from pool.map(function, group)


def stage(root, reviews, output, audit, *, workers=1):
    """Append an audit entry per attempted review. Never extract archive paths."""
    counts = {"staged": 0, "rejected": 0}

    def attempt(line):
        result = {"line_sha256": o.digest(line.encode())}
        try:
            check(len(line) < 16384, "oversized review")
            review = json.loads(line, object_pairs_hook=o.unique)
            return result, candidate(root, review)
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            FileNotFoundError,
            zipfile.BadZipFile,
            zlib.error,
            EOFError,
        ) as exc:
            result["reason"] = str(exc)[:240]
            return result, None

    audit.parent.mkdir(parents=True, exist_ok=True)
    with audit.open("a", encoding="utf-8") as log:
        for result, item in ordered(attempt, reviews, workers):
            if item is not None:
                try:
                    result["asset"] = publish(output, item)
                except ValueError as exc:
                    result["reason"] = str(exc)[:240]
            status = "staged" if "asset" in result else "rejected"
            counts[status] += 1
            print(json.dumps(dict(result, status=status)), file=log, flush=True)
    return counts


def records(stage, *, workers=1):
    def replay(d):
        key = o.ident(d.name)
        derived = o.blob(stage, key + "/derived.stl", o.LIMIT)
        item = verified(stage, key + "/", derived, replay=True)
        check(item[0]["asset_id"] == key, "changed staged identity")
        return item

    yield from ordered(replay, sorted(stage.glob("web27-*")), workers)


def freeze(stage, protected, output, *, workers=1):
    check(stage.is_dir(), "missing staging directory")
    return intake24.prepare_records(
        records(stage, workers=workers),
        protected,
        output,
        "Reviewed browser downloads. Preserve original credits, reviews and licenses.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    a = sub.add_parser("stage")
    for key in ("root", "reviews", "output", "audit"):
        a.add_argument("--" + key, required=True, type=Path)
    b = sub.add_parser("freeze")
    b.add_argument("--stage", required=True, type=Path)
    b.add_argument("--protected", required=True, type=Path, nargs="+")
    b.add_argument("--output", required=True, type=Path)
    for subparser in (a, b):
        subparser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "stage":
        with args.reviews.open(encoding="utf-8") as lines:
            print(stage(args.root, lines, args.output, args.audit, workers=args.workers))
    else:
        print(freeze(args.stage, args.protected, args.output, workers=args.workers))
