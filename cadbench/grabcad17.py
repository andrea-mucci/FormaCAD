"""Offline intake for individually reviewed GrabCAD files. No account access."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile

from . import inventory16 as inv, organic16 as org
from .inventory16 import check


def template():
    return dict(
        schema=org.SCHEMA,
        asset_id="part",
        project_id="project",
        family_id="family",
        component_id="body",
        parent_asset_ids=[],
        creator_id="",
        creator_credit="",
        source="",
        revision="",
        retrieved_utc="",
        split="train",
        units="mm",
        unit_evidence="",
        path="",
        sha256="",
        status="pending",
        evidence=dict(path="", sha256=""),
        rights=dict(
            license="",
            evidence_id="",
            acquisition="unknown",
            local_training="unknown",
            commercial_use="unknown",
            redistribution="unknown",
            weight_release="unknown",
        ),
    )


def review(root, row):
    org.validate(row)
    check(
        re.fullmatch(r"https://(?:www\.)?grabcad\.com/library/[A-Za-z0-9_-]+/?", row["source"]),
        "expected canonical GrabCAD library URL",
    )
    check(
        not row["parent_asset_ids"] and row.get("caption") is None,
        "review ancestry and captions separately",
    )
    evidence = row.get("evidence")
    check(isinstance(evidence, dict), "missing evidence")
    org.asset(root, evidence, 1024**2)
    check(evidence.get("sha256") != row["sha256"], "independent evidence required")
    check(isinstance(row.get("path"), str), "missing path")
    return Path(row["path"]).suffix.lower()


def native_summary(raw):
    # Validate directory, traversal and expansion bounds before accessing a fixed member.
    inv.archive(raw, [inv.TOTAL])
    with zipfile.ZipFile(BytesIO(raw)) as z:
        check("Document.xml" in z.namelist(), "missing native document")
        root = inv.xml(z.read("Document.xml"))
    check(root.tag == "Document", "invalid native document")
    types = Counter()
    for item in root.findall("./Objects/Object"):
        name = item.get("type", "")
        check(re.fullmatch(r"[A-Za-z0-9_:]{1,128}", name), "invalid native type")
        types[name] += 1
    check(types, "missing native object types")
    return dict(
        object_types=dict(types),
        embedded_license_fields=any(
            "licen" in p.get("name", "").lower() for p in root.findall("./Properties/Property")
        ),
        scope="XML inventory only",
        training_approved=False,
    )


def triangulate(raw):
    # Basic STEP exchange only. No external document resolution or XDE assembly loader.
    check(
        raw.lstrip().startswith(b"ISO-10303-21;")
        and not re.search(rb"(?i)\b(?:REFERENCE|ANCHOR|EXTERNAL_SOURCE|DOCUMENT_FILE)\b", raw),
        "unsupported STEP exchange or external reference",
    )
    worker = Path(__file__).with_name("grabcad17_step.py").resolve()
    with TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp / "source.step").write_bytes(raw)
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(worker)],
                cwd=tmp,
                env=dict(
                    HOME=d,
                    TMPDIR=d,
                    PATH="/usr/bin:/bin",
                    OPENBLAS_NUM_THREADS="1",
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            raise ValueError("STEP worker timeout") from None
        check(result.returncode == 0, "STEP worker rejected input or hit a resource limit")
        return org.blob(tmp, "mesh.obj", org.LIMIT)


def prepare(manifest, stage):
    rows = org.inventory(manifest)
    check(len(rows) <= 100, "batch limit")
    errors = {}
    native = {}
    suffix = {}
    by_digest = defaultdict(list)
    by_url = defaultdict(list)
    for key, r in rows.items():
        if isinstance(r.get("sha256"), str):
            by_digest[r["sha256"]].append(key)
        if isinstance(r.get("source"), str):
            by_url[r["source"].rstrip("/").split("/")[-1].lower()].append(key)
        try:
            suffix[key] = review(manifest.parent, r)
        except (ValueError, OSError, TypeError) as exc:
            errors[key] = str(exc)
    for keys in by_digest.values():
        rights = {json.dumps(rows[k].get("rights"), sort_keys=True) for k in keys}
        if len(rights) > 1 or any(k in errors for k in keys):
            for k in keys:
                errors.setdefault(k, "disputed source bytes")
    for keys in by_url.values():
        if len({str(rows[k].get("split")) for k in keys}) > 1:
            for k in keys:
                errors.setdefault(k, "source project crosses splits")
    org.isolate(rows, {}, errors, True)
    ready = []
    for key, r in rows.items():
        if key in errors:
            continue
        try:
            ext = suffix[key]
            check(ext in (".fcstd", ".stl", ".step", ".stp"), "unsupported format")
            raw = org.asset(manifest.parent, r, org.LIMIT)
            if ext == ".fcstd":
                native[key] = dict(
                    source=r["source"],
                    sha256=r["sha256"],
                    creator_credit=r["creator_credit"],
                    **native_summary(raw),
                )
                errors[key] = "native inventory only"
                continue
            step = ext in (".step", ".stp")
            if step:
                check(r["units"] == "mm", "STEP output uses mm")
            data = triangulate(raw) if step else raw
            name = key + (".obj" if step else ".stl")
            path = stage / "mesh" / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
            ready.append(
                dict(
                    r,
                    path="mesh/" + name,
                    sha256=org.digest(data),
                    grabcad17=dict(
                        source_sha256=r["sha256"],
                        format=ext,
                        method="OCCT tessellation 0.05 / 0.2 rad, mm" if step else "unchanged STL",
                    ),
                )
            )
        except (ValueError, OSError, ET.ParseError, zipfile.BadZipFile) as exc:
            errors[key] = str(exc)
    target = stage / "inventory.jsonl"
    target.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in ready))
    dataset = stage / "dataset"
    if ready:
        org.build(target, dataset, creator_holdout=True)
        errors.update(json.loads((dataset / "quarantine.json").read_text()))
        target.rename(stage / "candidates.jsonl")
        # Failed geometry must not be offered as input to later joint builds.
        for r in ready:
            if r["asset_id"] in errors:
                (stage / r["path"]).unlink()
        target.write_text(
            "".join(
                json.dumps(r, allow_nan=False) + "\n" for r in ready if r["asset_id"] not in errors
            )
        )
    else:
        dataset.mkdir()
        (dataset / "index.jsonl").write_text("")
    report = dict(
        inputs=len(rows),
        accepted=len(rows) - len(errors),
        withheld=len(errors),
        native_inventoried=len(native),
        publication_approved=False,
    )
    for name, obj in [("quarantine", errors), ("native", native), ("summary", report)]:
        org.write(stage / (name + ".json"), obj)
    return report


def build(manifest, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), "choose a fresh output")
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "batch"
        stage.mkdir(mode=0o700)
        report = prepare(Path(manifest), stage)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("template")
    p = sub.add_parser("build")
    p.add_argument("manifest", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                template() if args.command == "template" else build(args.manifest, args.output),
                indent=None if args.command == "template" else 2,
            )
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
