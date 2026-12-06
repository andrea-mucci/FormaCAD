"""Ingest locally reviewed browser downloads with per-file CC0 evidence."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

import formacad.data.source_intake as source_intake_module
import formacad.data.topology_intake as topology_intake_module
import formacad.data.sources as sources_module
import formacad.data.mesh_io as mesh_io_module
import formacad.inspect.printability as printability_module
from formacad.data.mesh_io import check

LIMIT = 64 * 1024**2
load = topology_intake_module.load


def listing(url):
    match = re.fullmatch(
        r"https://www\.printables\.com/model/([1-9][0-9]*)(?:-[a-zA-Z0-9_-]+)?(?:/files)?/?", url
    )
    if match:
        return "printables-" + match[1]
    match = re.fullmatch(r"https://grabcad\.com/library/([a-zA-Z0-9_-]+)/?", url)
    check(match, "expected public model listing")
    return "grabcad-" + match[1]


def payload(raw, review, *, limit=sources_module.LIMIT):
    name = sources_module.text(review["member"])
    check(
        not re.search(r"[\\:\x00-\x1f]", name)
        and all(x not in ("", ".", "..") for x in name.split("/")),
        "unsafe member",
    )
    if review["file"].lower().endswith(".zip"):
        with zipfile.ZipFile(BytesIO(raw)) as z:
            matches = [i for i in z.infolist() if i.filename == name]
            check(
                len(matches) == 1 and len(z.infolist()) <= 1024,
                "missing or duplicate archive entry",
            )
            info = matches[0]
            check(
                info.compress_type in (0, 8)
                and 0 < info.file_size <= limit
                and not info.flag_bits & 1,
                "unsupported member",
            )
            with z.open(info) as stream:
                data = stream.read(limit + 1)
            check(len(data) == info.file_size, "bad member size")
    else:
        check(
            name == Path(review["file"]).name and len(raw) <= limit, "unexpected filename or size"
        )
        data = raw
    check(sources_module.digest(data) == review["member_sha256"], "changed member")
    return data


def step(raw):
    check(
        raw.lstrip().startswith(b"ISO-10303-21;")
        and not re.search(rb"(?i)\b(?:REFERENCE|ANCHOR|EXTERNAL_SOURCE|DOCUMENT_FILE)\b", raw),
        "unsupported STEP",
    )
    worker = (Path(__file__).resolve().parents[2] / "cadbench/catalog26_step.py").resolve()
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder)
        (p / "source.step").write_bytes(raw)
        try:
            subprocess.run(
                [sys.executable, "-I", str(worker)],
                cwd=p,
                env=dict(
                    HOME=folder,
                    TMPDIR=folder,
                    PATH="/usr/bin:/bin",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=100,
                check=True,
            )
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            raise ValueError("STEP worker refused model") from exc
        return mesh_io_module.read_mesh(
            sources_module.blob(p, "mesh.obj", sources_module.LIMIT), ".obj"
        ), float(sources_module.blob(p, "volume", 128))


def convert(data, suffix):
    volume = None
    if suffix in (".step", ".stp"):
        tri, volume = step(data)
    else:
        tri = mesh_io_module.read_mesh(data, suffix, binary_limit=mesh_io_module.BINARY_LIMIT)
    # Identify roundoff at rotational seams without bridging measurable gaps.
    tri[np.abs(tri) < 1e-10] = 0.0
    if len(tri) > mesh_io_module.MAX_FACES:
        from formacad.data.spline_intake import simplify

        return simplify(tri, limit=mesh_io_module.BINARY_LIMIT)
    tri, _ = printability_module.orient(tri.astype("<f4").astype(float))
    if volume is not None:
        check(
            np.isclose(mesh_io_module.inspect(tri)[0]["volume_mm3"], volume, rtol=0.01, atol=0),
            "STEP volume drift",
        )
    return topology_intake_module.binary(tri)


def validate(review):
    check(
        review["approved"] is True
        and review["rights_checked"] is True
        and review["license_url"] == topology_intake_module.CC0,
        "review and explicit CC0 required",
    )
    text = sources_module.text(review["license_text"])
    check(
        re.search(r"\bCC0(?:[- ]1\.0)?\b", text, re.I)
        and not re.search(
            r"\b(?:noncommercial|non-commercial|no derivatives|all rights reserved)\b", text, re.I
        ),
        "ambiguous license",
    )
    listing(review["source"])
    check(review["role"] in ("training", "evaluation_only"), "invalid role")
    for field in ("creator", "title", "credit", "file", "member", "retrieved_utc"):
        check(
            not re.search(r"[\x00-\x1f]", sources_module.text(review[field])),
            "invalid listing field",
        )
    check(
        isinstance(review["aliases"], list)
        and all(source_intake_module.credit(sources_module.text(s)) for s in review["aliases"]),
        "invalid aliases",
    )
    source = review.get("original_source")
    check(
        source is None or re.fullmatch(r"https://www\.thingiverse\.com/thing:[1-9][0-9]*", source),
        "review upstream source",
    )
    sources_module.ident(review["family"])


def record(review, raw):
    validate(review)
    check(sources_module.digest(raw) == review["sha256"], "changed download")
    data = payload(raw, review)
    suffix = Path(review["member"]).suffix.lower()
    check(suffix in (".stl", ".obj", ".step", ".stp"), "unsupported format")
    derived = convert(data, suffix)
    native = suffix in (".step", ".stp")
    changes = (
        ("Union of STEP solids and tessellation. " if native else "")
        + "Near-zero coordinates below 1e-10 mm snapped to zero. Winding checked and oriented outward. Binary STL and derived observations."
    )
    if (
        suffix == ".stl"
        and len(data) >= 84
        and len(data) == 84 + 50 * int.from_bytes(data[80:84], "little")
        and int.from_bytes(data[80:84], "little") > mesh_io_module.MAX_FACES
    ):
        changes += " VTK simplification with Euler and volume checks."
    return manifest_record(review, raw, derived, changes, "web26-")


def manifest_record(review, raw, derived, changes, prefix):
    """Share the private catalog metadata schema across conversion versions."""
    suffix = Path(review["member"]).suffix.lower()
    evidence = json.dumps(review, sort_keys=True).encode()
    check(len(evidence) < 16384, "review too large")
    project = listing(review["source"])
    key = prefix + sources_module.digest((project + review["member_sha256"]).encode())[:32]
    train = review["role"] == "training"
    native = suffix in (".step", ".stp")
    row = dict(
        schema=sources_module.SCHEMA,
        asset_id=key,
        component_id=key,
        project_id=sources_module.ident(project),
        family_id=review["family"],
        project_title=review["title"],
        creator_id="web-"
        + sources_module.digest(source_intake_module.credit(review["creator"]).encode())[:24],
        creator_credit=review["credit"],
        source=review["source"],
        revision=review["sha256"],
        retrieved_utc=review["retrieved_utc"],
        parent_asset_ids=[],
        path="mesh/" + key + ".stl",
        sha256=sources_module.digest(derived),
        units="mm",
        scale_verified=False,
        unit_evidence="STEP imported in millimetres"
        if native
        else "Assume millimetres for unitless surface",
        split="train" if train else "test",
        status="reviewed",
        rights=dict(
            license="CC0 1.0",
            license_url=topology_intake_module.CC0,
            evidence_id=key,
            acquisition="allow",
            local_training="allow",
            local_evaluation="unknown" if train else "allow",
            commercial_use="unknown",
            redistribution="deny",
            weight_release="deny",
        ),
        caption=None,
        intended_use=review["role"],
        changes=changes,
        evidence=dict(
            source_sha256=review["member_sha256"],
            review_sha256=sources_module.digest(evidence),
            archive_sha256=review["sha256"],
            original_source=review.get("original_source"),
            aliases=[review["creator"], *review["aliases"]],
        ),
    )
    if review.get("reviewed_distinct"):
        row["evidence"]["reviewed_distinct"] = review["reviewed_distinct"]
    sources_module.validate(row)
    return row, derived, {"download": raw, "review.json": evidence}


def candidate(root, review):
    validate(review)
    return record(review, sources_module.blob(root, review["file"], LIMIT))


def verify(batch, prefix, row, raw):
    evidence = sources_module.blob(batch, prefix + "review.json", 16384)
    check(sources_module.digest(evidence) == row["evidence"]["review_sha256"], "changed review")
    expected, derived, _ = record(
        json.loads(evidence, object_pairs_hook=sources_module.unique),
        sources_module.blob(batch, prefix + "download", LIMIT),
    )
    check(row == expected and derived == raw, "changed conversion or provenance")


def aliases(row):
    e = row.get("evidence", {})
    if not isinstance(e, dict):
        e = {}
    names = [row["creator_credit"].removesuffix(" via GrabCAD"), *e.get("aliases", [])]
    tags = {("credit", source_intake_module.credit(s)) for s in names}
    if e.get("original_source"):
        tags.add(("source", e["original_source"]))
    url = row["source"]
    if url.startswith(("https://www.printables.com/model/", "https://grabcad.com/library/")):
        try:
            tags.add(("listing", listing(url)))
        except ValueError:
            pass
    return tags


def conflicts(row, meta, sig, metadata, signatures):
    """Fail closed on similar surface distributions unless individually reviewed.

    The descriptor can confuse a thin vessel with a filled cylinder. Require
    a documented decision for each flagged normalized mesh digest plus
    disagreement in compactness or, for Gen-27, closed-surface genus.
    Identity and byte collisions are checked separately and cannot be waived.
    """
    if not source_intake_module.near(sig, signatures):
        return False
    decisions = (
        row["evidence"].get("reviewed_distinct", {})
        if row["asset_id"].startswith(("web26-", "web27-"))
        else {}
    )
    if not decisions:
        return True

    def compactness(m):
        return m["area_mm2"] ** 1.5 / m["volume_mm3"]

    for old, other in zip(metadata, signatures, strict=True):
        if not source_intake_module.near(sig, [other]):
            continue
        reason = decisions.get(old["normalized_sha256"])
        if not isinstance(reason, str) or not reason.strip():
            return True
        a, b = compactness(meta), compactness(old)
        if max(a, b) >= 1.5 * min(a, b):
            continue
        if row["asset_id"].startswith("web27-"):
            # Both indexes contain checked, closed, connected, orientable
            # triangle meshes. Euler = V - F/2 and genus = 1 - Euler/2.
            delta = (meta["vertices"] - old["vertices"]) - (meta["faces"] - old["faces"]) / 2
            if abs(delta) >= 6:
                continue
        return True
    return False


def prepare(root, reviews, protected, output):
    check(all(r["role"] == "training" for r in reviews), "evaluation cannot enter training")
    return topology_intake_module.prepare_records(
        (candidate(root, r) for r in reviews),
        protected,
        output,
        "Browser downloads. Preserve each item's original source, creator and review evidence.",
    )


def evaluate_only(root, review, protected, output):
    """One new project. Shared test authors are allowed and disclosed."""
    check(
        review["role"] == "evaluation_only" and not output.exists(),
        "need an evaluation item and fresh destination",
    )
    row, raw, files = candidate(root, review)
    tri = mesh_io_module.read_mesh(raw, ".stl")
    meta, arrays = mesh_io_module.targets(tri)
    own = (
        source_intake_module.tags(row, meta["normalized_sha256"])
        | source_intake_module.identities(row)
        | aliases(row)
    )
    shared = False
    count = 0
    for d in protected:
        for line in (d / "index.jsonl").read_text().splitlines():
            item = json.loads(line, object_pairs_hook=sources_module.unique)
            other = item["provenance"]
            overlap = own & (
                source_intake_module.tags(other, item["mesh"]["normalized_sha256"])
                | source_intake_module.identities(other)
                | aliases(other)
            )
            if overlap:
                check(
                    item["split"] == other["split"] == "test"
                    and all(k in ("creator", "credit") for k, _ in overlap),
                    "project, geometry, family or training creator overlap",
                )
                shared = True
            count += 1
    _, signatures = topology_intake_module.exclusions(protected)
    check(
        count == len(signatures)
        and not source_intake_module.near(
            source_intake_module.describe(arrays["points_mm"]), signatures
        ),
        "possible repeated geometry",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "release"
        (stage / "mesh").mkdir(parents=True)
        (stage / row["path"]).write_bytes(raw)
        evidence = stage / "original" / row["asset_id"]
        evidence.mkdir(parents=True)
        for name, data in files.items():
            (evidence / name).write_bytes(data)
        (stage / "inventory.jsonl").write_text(json.dumps(row) + "\n")
        (stage / "CREDITS.txt").write_text(
            "\n".join(
                [
                    "Evaluation only. Never fit, tune or select models on this project.",
                    row["project_title"],
                    row["creator_credit"],
                    row["source"],
                    row["rights"]["license_url"],
                    row["changes"],
                ]
            )
        )
        sources_module.write(
            stage / "screening.json",
            dict(
                shared_test_creator=shared,
                protected_indexes=[
                    sources_module.digest((d / "index.jsonl").read_bytes()) for d in protected
                ],
            ),
        )
        summary = sources_module.build(stage / "inventory.jsonl", stage / "bounded")
        check(summary["accepted"] == 1, "quarantined geometry")
        stage.rename(output)
    return dict(evaluation_projects=1, shared_test_creator=shared)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "review", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--protected", required=True, nargs="+", type=Path)
    p.add_argument("--evaluation-only", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    reviews = json.loads(a.review.read_text(), object_pairs_hook=sources_module.unique)
    if a.evaluation_only:
        check(len(reviews) == 1, "one evaluation project per release")
        print(evaluate_only(a.root, reviews[0], a.protected, a.output))
    else:
        print(prepare(a.root, reviews, a.protected, a.output))


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {
        "intake22": "source_intake_module",
        "intake24": "topology_intake_module",
        "o": "sources_module",
        "mesh": "mesh_io_module",
        "print19": "printability_module",
    },
)
