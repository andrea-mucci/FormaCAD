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

import formacad.data.solid_catalog as solid_catalog_module
import formacad.data.topology_intake as topology_intake_module
import formacad.data.sources as sources_module
from formacad.data.mesh_io import check

LIMIT = 64 * 1024**2
load = topology_intake_module.load


def validate(review):
    solid_catalog_module.validate(review)
    check(review["role"] == "training", "training reviews only")


def checked(root, name, review):
    validate(review)
    raw = sources_module.blob(root, name, LIMIT)
    check(sources_module.digest(raw) == review["sha256"], "changed download")
    data = solid_catalog_module.payload(raw, review, limit=LIMIT)
    suffix = Path(review["member"]).suffix.lower()
    check(suffix in (".stl", ".obj"), "select a surface mesh")
    return raw, data, suffix


def convert(data, suffix):
    worker = Path(__file__).with_name("mesh_worker.py").resolve()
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
                raise ValueError(sources_module.blob(root, "refused", 2048).decode())
            raise RuntimeError(f"converter failed ({status.returncode})")
        return sources_module.blob(root, "derived.stl", sources_module.LIMIT), json.loads(
            sources_module.blob(root, "metrics.json", 16384)
        )


def record(review, raw, derived):
    stats = review["conversion"]
    check(sources_module.digest(derived) == review["derived_sha256"], "changed derived geometry")
    changes = "Float32 STL. Near-zero coordinates snapped. Winding checked and oriented outward. "
    changes += f"Faces {stats['before']['faces']} to {stats['after']['faces']}. "
    if stats["before"]["faces"] != stats["after"]["faces"]:
        changes += "VTK reduction with area, volume, extent and Euler checks. "
    changes += "Registered observations and section labels."
    row, data, files = solid_catalog_module.manifest_record(review, raw, derived, changes, "web27-")
    if "reviewed_component" in review:
        row["evidence"]["reviewed_component"] = sources_module.ident(review["reviewed_component"])
    return row, data, files


def component_group(row):
    """Require matching project, family and authorship for distinct named parts."""
    if row["asset_id"].startswith("web27-") and row["evidence"].get("reviewed_component"):
        return tuple(
            row[k] for k in ("project_id", "source", "family_id", "creator_id", "creator_credit")
        )
    return None


def verified(root, prefix, derived, *, replay=False):
    evidence = sources_module.blob(root, prefix + "review.json", 16384)
    review = json.loads(evidence, object_pairs_hook=sources_module.unique)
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
    review = dict(review, conversion=metrics, derived_sha256=sources_module.digest(derived))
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
                    sources_module.blob(output, key + "/" + f.name, LIMIT) == f.read_bytes()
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
        result = {"line_sha256": sources_module.digest(line.encode())}
        try:
            check(len(line) < 16384, "oversized review")
            review = json.loads(line, object_pairs_hook=sources_module.unique)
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
        key = sources_module.ident(d.name)
        derived = sources_module.blob(stage, key + "/derived.stl", sources_module.LIMIT)
        item = verified(stage, key + "/", derived, replay=True)
        check(item[0]["asset_id"] == key, "changed staged identity")
        return item

    yield from ordered(replay, sorted(stage.glob("web27-*")), workers)


def freeze(stage, protected, output, *, workers=1):
    check(stage.is_dir(), "missing staging directory")
    return topology_intake_module.prepare_records(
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


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"old": "solid_catalog_module", "intake24": "topology_intake_module", "o": "sources_module"},
)
