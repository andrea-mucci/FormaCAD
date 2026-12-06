"""Resumable private intake of reviewed Smithsonian shell and coral meshes."""

import formacad.data.mesh_worker as mesh_worker_module
import formacad.solvers.transfer as transfer_module
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import io
from itertools import batched
import json
import os
import re
from pathlib import Path
import tempfile
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

import formacad.data.solid_catalog as solid_catalog_module
import formacad.data.source_intake as source_intake_module
import formacad.data.section_intake as section_intake_module
import formacad.data.topology_intake as topology_intake_module
import formacad.data.spline_intake as spline_intake_module
import formacad.data.observations as observations_module
import formacad.data.sources as sources_module
import formacad.data.mesh_io as mesh_io_module
import formacad.data.scans as scans_module
import formacad.inspect.topology as topology_module
from formacad.data.mesh_io import check

VERSION = "formacad.private.scan28.v1"
load = topology_intake_module.load


def record(review, original, derived):
    authorize(review)
    check(len(original) == review["size_bytes"], "changed source length")
    row, files = spline_intake_module.metadata(review, original)
    check(sources_module.digest(derived) == row["sha256"], "changed derived geometry")
    stats = review["conversion"]
    check(mesh_worker_module.close(stats["before"], stats["after"]), "invalid reduction")
    row["evidence"]["conversion_schema"] = VERSION
    row["changes"] = (
        "Static surface in assumed millimetres from declared metres. "
        "Retained root rotation, omitted translation, Z up. "
        f"Removed {stats['duplicates']} repeated facets. Discarded detached area fraction {stats['discarded_area_fraction']:.8g}. "
        f"Checked outward winding. Faces {stats['before']['faces']} to {stats['after']['faces']} with checked quadric reduction where needed. Sampled observations."
    )
    return row, files


def verify(batch, prefix, row, derived, *, replay=False):
    evidence = sources_module.blob(batch, prefix + "review.json", sources_module.LIMIT)
    review = json.loads(evidence, object_pairs_hook=sources_module.unique)
    original = sources_module.blob(batch, prefix + "source.glb", spline_intake_module.LIMIT)
    expected, files = record(review, original, derived)
    check(row == expected and evidence == files["review.json"], "changed scan provenance")
    if replay:
        raw, stats = scans_module.convert(original)
        check(raw == derived and stats == review["conversion"], "conversion replay mismatch")


def authorize(review):
    # Validate the complete catalog record and concrete resource before any download.
    check(review["rights_checked"] is True and review["role"] == "training", "unreviewed source")
    check(
        review["approved"] is True
        and type(review["size_bytes"]) is int
        and 1 <= review["size_bytes"] <= spline_intake_module.LIMIT,
        "invalid review",
    )
    spline_intake_module.resource(review, review["size_bytes"])
    check(not re.search(r"%(?!20)", review["mesh_url"]), "unsupported encoded path")


class Direct(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("redirect requires review")


def source(root, review, download):
    authorize(review)
    name = review["package_id"] + ".glb"
    if download and not (root / name).exists():
        root.mkdir(parents=True, exist_ok=True)
        request = Request(
            review["mesh_url"], headers={"User-Agent": "FormaCAD/28 private geometry research"}
        )
        with build_opener(Direct()).open(request, timeout=45) as response:
            data = response.read(spline_intake_module.LIMIT + 1)
        check(
            len(data) == review["size_bytes"] and sources_module.digest(data) == review["sha256"],
            "download mismatch",
        )
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            f = Path(tmp) / "item"
            f.write_bytes(data)
            f.replace(root / name)
    data = sources_module.blob(root, name, spline_intake_module.LIMIT)
    check(
        len(data) == review["size_bytes"] and sources_module.digest(data) == review["sha256"],
        "source mismatch",
    )
    return data


def publish(stage, review, original, derived, stats):
    review = dict(review, derived_sha256=sources_module.digest(derived), conversion=stats)
    row, files = record(review, original, derived)
    tri = mesh_io_module.read_mesh(derived, ".stl")
    meta, arrays = mesh_io_module.targets(tri)
    labels = dict(**section_intake_module.topology(tri), profiles=topology_module.reference(tri))
    features = np.stack([topology_module.observe(tri), observations_module.features(arrays)])
    key = row["asset_id"]
    stage.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=stage) as tmp:
        d = Path(tmp) / "item"
        d.mkdir()
        for name, data in files.items():
            (d / name).write_bytes(data)
        (d / "mesh.stl").write_bytes(derived)
        np.savez_compressed(d / "observations.npz", **arrays)
        sources_module.write(
            d / "item.json",
            dict(
                row=row,
                meta=meta,
                labels=labels,
                features=features.tolist(),
                observations_sha256=sources_module.digest((d / "observations.npz").read_bytes()),
            ),
        )
        (d / "SHA256").write_text(sources_module.digest((d / "item.json").read_bytes()))
        d.rename(stage / key)
    return key


def read(stage, key):
    prefix = sources_module.ident(key) + "/"
    data = sources_module.blob(stage, prefix + "item.json", sources_module.LIMIT)
    check(
        sources_module.digest(data) == sources_module.blob(stage, prefix + "SHA256", 64).decode(),
        "changed staged record",
    )
    item = json.loads(data, object_pairs_hook=sources_module.unique)
    row = item["row"]
    check(row["asset_id"] == key, "changed identity")
    derived = sources_module.blob(stage, prefix + "mesh.stl", sources_module.LIMIT)
    verify(stage, prefix, row, derived)
    raw = sources_module.blob(stage, prefix + "observations.npz", sources_module.LIMIT)
    check(sources_module.digest(raw) == item["observations_sha256"], "changed observations")
    check(
        item["labels"]["normalized_sha256"] == item["meta"]["normalized_sha256"], "changed labels"
    )
    return item, derived, raw


def attempt(job):
    root, stage, line, download = job
    result = dict(review_sha256=sources_module.digest(line.encode()))
    try:
        check(len(line) < sources_module.LIMIT, "review too large")
        review = json.loads(line, object_pairs_hook=sources_module.unique)
        check(
            not {"conversion", "derived_sha256", "retrieved_utc"} & review.keys(),
            "reserved generated fields",
        )
        original = source(root, review, download)
        key = "si-" + review["package_id"]
        result["asset"] = key
        if (stage / key).exists():
            read(stage, key)
            previous = json.loads(
                sources_module.blob(stage, key + "/review.json", sources_module.LIMIT)
            )
            for field in ("derived_sha256", "conversion", "retrieved_utc"):
                previous.pop(field)
            check(review == previous, "different review for staged scan")
            result["status"] = "resumed"
        else:
            review["retrieved_utc"] = datetime.fromtimestamp(
                (root / (review["package_id"] + ".glb")).stat().st_mtime, timezone.utc
            ).isoformat()
            publish(stage, review, original, *scans_module.convert(original))
            result["status"] = "staged"
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        OSError,
    ) as exc:
        result.update(status="rejected", reason=str(exc)[:240])
    return result


def stage(root, reviews, output, audit, *, workers=1, download=False):
    check(1 <= workers <= 8, "use one to eight workers")
    audit.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with audit.open("a") as log, ProcessPoolExecutor(workers) as pool:
        for group in batched(reviews, workers):
            for result in pool.map(attempt, ((root, output, line, download) for line in group)):
                status = result["status"]
                counts[status] = counts.get(status, 0) + 1
                print(json.dumps(result), file=log, flush=True)
    return counts


def tags(row, digest):
    return (
        source_intake_module.tags(row, digest)
        | source_intake_module.identities(row)
        | solid_catalog_module.aliases(row)
    )


def signature(meta, arrays, *, held_out):
    points = arrays["points_mm"].astype(float)
    delta = points - points.mean(0)
    radius = np.linalg.norm(delta, axis=1)
    alignment = np.sum(arrays["normals"] * delta, axis=1) / np.maximum(radius, 1e-12)
    return dict(
        coarse=source_intake_module.describe(points.astype(np.float32)),
        normals=np.quantile(alignment, np.linspace(0.05, 0.95, 19)),
        compactness=meta["area_mm2"] ** 1.5 / meta["volume_mm3"],
        genus=1 - (2 * meta["vertices"] - meta["faces"]) // 4,
        fingerprint=meta["normalized_sha256"],
        held_out=held_out,
    )


def distinction(a, b):
    """Return evidence for a distinct training shape, or refuse a coarse match."""
    if a["held_out"] or b["held_out"]:
        return None
    ratio = max(a["compactness"], b["compactness"]) / min(a["compactness"], b["compactness"])
    delta = float(np.mean(np.abs(a["normals"] - b["normals"])))
    handles = abs(a["genus"] - b["genus"])
    if ratio >= 1.5 or handles >= 3 or delta >= 0.12:
        return dict(compactness_ratio=ratio, genus_gap=handles, normal_gap=delta)
    return None


def protection(roots):
    check(roots, "need previous training and evaluation indexes")
    blocked = set()
    signatures = []
    for item, raw in transfer_module.records(roots):
        row = item["provenance"]
        own = tags(row, item["mesh"]["normalized_sha256"])
        if (
            item["split"] == row["split"] == "train"
            and row.get("intended_use") == "training"
            and row["creator_id"] == "smithsonian-institution"
            and row["asset_id"].startswith("si-")
        ):
            # Further specimens from this archive remain on the training side.
            # Any held-out use of the same identities still blocks them.
            own -= source_intake_module.identities(row)
            own.add(("specimen_title", source_intake_module.credit(row["project_title"])))
        blocked.update(own)
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            signatures.append(
                signature(
                    item["mesh"],
                    z,
                    held_out=item["split"] != "train"
                    or row["split"] != "train"
                    or row.get("intended_use") == "evaluation_only",
                )
            )
    check(signatures, "empty protected indexes")
    return blocked, signatures


def screen(item, observations, blocked, signatures):
    row = item["row"]
    own = tags(row, item["meta"]["normalized_sha256"])
    own.add(("specimen_title", source_intake_module.credit(row["project_title"])))
    if own & blocked:
        return "identity", {}
    with np.load(io.BytesIO(observations), allow_pickle=False) as z:
        sig = signature(item["meta"], z, held_out=False)
    evidence = {}
    matches = source_intake_module.near_mask(sig["coarse"], [v["coarse"] for v in signatures])
    for pos in np.flatnonzero(matches):
        old = signatures[pos]
        detail = distinction(sig, old)
        if detail is None:
            return ("held_out_similarity" if old["held_out"] else "training_similarity"), {}
        evidence[old["fingerprint"]] = detail
    blocked.update(own - source_intake_module.identities(row))
    signatures.append(sig)
    return "accepted", evidence


def build(stage, protected, output):
    check(not output.exists(), "use a fresh destination")
    indexes = [sources_module.digest((d / "index.jsonl").read_bytes()) for d in protected]
    return _assemble(stage, protected, output, indexes, protection(protected))


def _assemble(stage, protected, output, indexes, history):
    check(not output.exists(), "use a fresh destination")
    blocked, signatures = history
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        batch = Path(tmp) / "batch"
        release = batch / "release"
        train = batch / "train"
        bounded = release / "bounded"
        for d in (train, release / "mesh", bounded / "train"):
            d.mkdir(parents=True)
        rows = {}
        labels = {}
        features = []
        audit = {}
        index = []
        credits = [
            "Smithsonian Open Access. Private training only. Retain credits, reviews and source files."
        ]
        for folder in sorted(stage.glob("si-*")):
            key = folder.name
            item, derived, observations = read(stage, key)
            status, matches = screen(item, observations, blocked, signatures)
            audit[key] = dict(status=status, distinguished_training_pairs=matches)
            if status != "accepted":
                continue
            row = rows[key] = item["row"]
            (release / row["path"]).write_bytes(derived)
            original = release / "original" / key
            original.mkdir(parents=True)
            for name in ("source.glb", "review.json"):
                (original / name).write_bytes(
                    sources_module.blob(stage, key + "/" + name, sources_module.LIMIT)
                )
            labels[key] = item["labels"]
            features.append(item["features"])
            rel = "train/" + key + ".npz"
            (bounded / rel).write_bytes(observations)
            index.append(
                dict(
                    asset_id=key,
                    split="train",
                    file=rel,
                    sha256=item["observations_sha256"],
                    mesh=item["meta"],
                    caption=None,
                    provenance=row,
                )
            )
            credits.extend(
                [
                    "",
                    key,
                    row["project_title"],
                    row["creator_credit"],
                    row["source"],
                    row["rights"]["license_url"],
                    row["changes"],
                ]
            )
        check(rows, "no eligible scans")
        check(
            indexes == [sources_module.digest((d / "index.jsonl").read_bytes()) for d in protected],
            "protected indexes changed",
        )
        for path, records in (
            (release / "inventory.jsonl", rows.values()),
            (bounded / "index.jsonl", index),
        ):
            path.write_text(
                "".join(json.dumps(v, sort_keys=True, allow_nan=False) + "\n" for v in records)
            )
        (release / "CREDITS.txt").write_text("\n".join(credits) + "\n")
        sources_module.write(release / "screening.json", audit)
        sources_module.write(bounded / "quarantine.json", {})
        sources_module.write(
            bounded / "summary.json",
            dict(
                schema=sources_module.SCHEMA,
                inventory_sha256=sources_module.digest_lines(rows),
                assets=len(rows),
                accepted=len(rows),
                quarantined=0,
                splits=dict(train=len(rows), validation=0, test=0),
                creator_holdout=False,
                points=2048,
                binary_stl_limit=mesh_io_module.MAX_FACES,
                seed=16,
                numpy=np.__version__,
                scope="Private training scans from one institution.",
            ),
        )
        path = train / "profiles.npz"
        np.savez_compressed(
            path,
            features=np.asarray(features),
            labels=np.array([labels[k]["profiles"] for k in rows]),
        )
        excluded = sorted(set(audit) - set(rows))
        sources_module.write(
            train / "manifest.json",
            dict(
                schema="formacad.private.sections24.v1",
                ids=list(rows),
                protected_indexes=indexes,
                excluded=excluded,
                labels=labels,
                sha256=sources_module.digest(path.read_bytes()),
                inventory_sha256=sources_module.digest_lines(rows),
            ),
        )
        load(batch, protected)
        check(
            sum(1 for _ in transfer_module.records([bounded])) == len(rows),
            "incomplete release",
        )
        batch.rename(output)
    return dict(accepted=len(rows), excluded=len(excluded))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    a = commands.add_parser("stage")
    for name in ("root", "reviews", "output", "audit"):
        a.add_argument("--" + name, type=Path, required=True)
    a.add_argument("--workers", type=int, default=1)
    a.add_argument("--download", action="store_true")
    b = commands.add_parser("freeze")
    b.add_argument("--stage", type=Path, required=True)
    b.add_argument("--protected", type=Path, nargs="+", required=True)
    b.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "stage":
        with args.reviews.open() as lines:
            print(
                stage(
                    args.root,
                    lines,
                    args.output,
                    args.audit,
                    workers=args.workers,
                    download=args.download,
                )
            )
    else:
        print(build(args.stage, args.protected, args.output))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "catalog26": "solid_catalog_module",
        "intake22": "source_intake_module",
        "intake23": "section_intake_module",
        "intake24": "topology_intake_module",
        "intake25": "spline_intake_module",
        "observations23": "observations_module",
        "o": "sources_module",
        "mesh": "mesh_io_module",
        "scan28": "scans_module",
        "topology23": "topology_module",
    },
)
