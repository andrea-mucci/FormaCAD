"""Recover saved visible solids without opening source documents or rebuilding history."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .fixtures import write_json
from .import_fc import MIB, _indexed, _read
from .phase1 import ROOT

INVENTORY = ROOT / "results/phase1-corpus/inventory.jsonl"
GROUPS = {
    "App::Part",
    "PartDesign::Body",
    "App::DocumentObjectGroup",
    "App::DocumentObjectGroupPython",
}
AUX = {
    "Sketcher::SketchObject",
    "Part::Part2DObjectPython",
    "PartDesign::Plane",
    "PartDesign::Line",
    "PartDesign::Point",
    "PartDesign::CoordinateSystem",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pose(ps):
    node = ps["Placement"].find("PropertyPlacement")
    xyz = [float(node.attrib["P" + a]) for a in "xyz"]
    q = [float(node.attrib["Q" + str(i)]) for i in range(4)]
    require(all(map(math.isfinite, xyz)) and abs(math.hypot(*q) - 1) < 1e-6, "invalid placement")
    return xyz + q


def select(raw, out):
    with ZipFile(io.BytesIO(raw)) as z:
        require(
            len(z.namelist()) == len(set(z.namelist())) <= 8192, "ambiguous or oversized archive"
        )
        doc = ET.fromstring(_read(z, "Document.xml", 16 * MIB))
        gui = (
            ET.fromstring(_read(z, "GuiDocument.xml", 16 * MIB))
            if "GuiDocument.xml" in z.namelist()
            else ET.Element("None")
        )
        types = {n: o.attrib["type"] for n, o in _indexed(doc.findall("Objects/Object")).items()}
        props = {
            n: _indexed(o.findall("Properties/Property"))
            for n, o in _indexed(doc.findall("ObjectData/Object")).items()
        }
        require(types.keys() == props.keys() and 0 < len(types) <= 4096, "invalid object table")
        require(
            not any(t.startswith(("App::Link", "Assembly::", "Mesh::")) for t in types.values()),
            "links, assemblies and meshes outside snapshot scope",
        )
        views = _indexed(gui.findall(".//ViewProvider"))

        def visible(n):
            value = props[n].get("Visibility")
            if value is None and n in views:
                value = views[n].find("Properties/Property[@name='Visibility']")
            require(value is not None and value.find("Bool") is not None, "missing visibility")
            b = value.find("Bool").get("value", "").lower()
            require(b in ("true", "false"), "invalid visibility")
            return b == "true"

        parent = {}
        for n, t in types.items():
            if t not in GROUPS or "Group" not in props[n]:
                continue
            for link in props[n]["Group"].findall("LinkList/Link"):
                child = link.get("value")
                require(child in types and child not in parent, "ambiguous or missing group member")
                parent[child] = n
        objects = []
        total = 0
        skipped = Counter()
        for n, t in types.items():
            if "Shape" not in props[n]:
                continue
            ancestors = []
            a = n
            while a in parent:
                a = parent[a]
                require(
                    a != n and a not in ancestors and len(ancestors) < 64, "cyclic or deep groups"
                )
                ancestors.append(a)
            if any(types[a] == "PartDesign::Body" for a in ancestors):
                skipped["body_member"] += 1
                continue
            if t in AUX:
                skipped["auxiliary"] += 1
                continue
            # Ordinary document groups organize objects but do not establish a coordinate frame.
            frames = [a for a in reversed(ancestors) if types[a] == "App::Part"]
            if not visible(n) or not all(visible(a) for a in frames):
                skipped["hidden"] += 1
                continue
            member = props[n]["Shape"].find("Part")
            require(member is not None and member.get("file"), "missing saved shape")
            name = member.get("file")
            total += z.getinfo(name).file_size
            require(total <= 96 * MIB and len(objects) < 128, "oversized selected geometry")
            blob = _read(z, name, 48 * MIB)
            path = out / f"shape-{len(objects)}.brep"
            path.write_bytes(blob)
            objects.append(
                dict(
                    name=n,
                    type=t,
                    brep=path.name,
                    brep_sha256=hashlib.sha256(blob).hexdigest(),
                    placement=pose(props[n]),
                    parents=[pose(props[a]) for a in frames],
                )
            )
        require(objects, "no visible saved solid candidates")
        kinds = {o["type"] for o in objects}
        category = (
            "plain_feature"
            if kinds == {"Part::Feature"}
            else "python_feature"
            if any("Python" in t for t in kinds)
            else "body"
            if "PartDesign::Body" in kinds
            else "legacy_partdesign"
            if any(t.startswith("PartDesign::") for t in kinds)
            else "other_part"
        )
        return dict(objects=objects, classification=category, skipped=dict(skipped))


def recover(raw, out, timeout=120):
    out.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="rejected",
        classification="unresolved",
        training_approved=False,
        stage="select",
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    try:
        require(0 < len(raw) <= 32 * MIB, "oversized or empty archive")
        recipe = select(raw, out)
        result.update(
            classification=recipe["classification"],
            objects=len(recipe["objects"]),
            skipped=recipe["skipped"],
            stage="export",
        )
        write_json(out / "recipe.json", recipe)
        with (out / "native.log").open("wb") as log:
            proc = subprocess.Popen(
                [
                    ROOT / "scripts/freecad-python",
                    Path(__file__).with_name("recovery_fc.py"),
                    out.resolve(),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise ValueError("native worker timeout")
        if (out / "failure.json").exists():
            failure = json.loads((out / "failure.json").read_text())
            result["stage"] = failure["stage"]
            raise ValueError(failure["reason"])
        require(rc == 0, "native worker failed")
        stats = json.loads((out / "verified.json").read_text())
        result.update(**stats, status="verified", stage="finished")
    except Exception as exc:
        result["reason"] = " ".join(str(exc).split())[:180] or type(exc).__name__
    write_json(out / "result.json", result)
    return result


def benchmark(cache, out, jobs, timeout, inventory=INVENTORY):
    manifest = inventory.read_bytes()
    rows = [r for r in map(json.loads, manifest.splitlines()) if r["source"] == "freecad"]
    require(len(set(r["sha256"] for r in rows)) == len(rows) > 0, "empty or duplicate sources")
    out.mkdir(parents=True, exist_ok=False)

    def one(pair):
        i, r = pair
        require(re.fullmatch("[0-9a-f]{40}", r["git_blob"]), "invalid cache identifier")
        path = cache / r["git_blob"]
        require(path.stat().st_size == r["bytes"] <= 2_000_000, "wrong cached size")
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == r["sha256"], "wrong source hash")
        result = recover(raw, out / f"{i:05d}", timeout)
        return dict(r, **result)

    with ThreadPoolExecutor(jobs) as pool, (out / "records.jsonl").open("w") as stream:
        records = []
        for row in pool.map(one, enumerate(rows)):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            records.append(row)
    matches = [r for r in records if r["status"] == "verified"]
    summary = dict(
        evaluated=len(records),
        verified=len(matches),
        single_solid=sum(r["solids"] == 1 for r in matches),
        multiple_solids=sum(r["solids"] > 1 for r in matches),
        solids=sum(r["solids"] for r in matches),
        verified_by_class=dict(Counter(r["classification"] for r in matches)),
        rejected_by_stage=dict(Counter(r["stage"] for r in records if r["status"] == "rejected")),
    )
    write_json(
        out / "report.json",
        dict(
            scope="Saved visible solid snapshots only. Reopened native and STEP geometry checked against stored BREPs. No source recomputation, design history, training approval or single-part grades.",
            inventory_sha256=hashlib.sha256(manifest).hexdigest(),
            timeout_seconds=timeout,
            summary=summary,
            records=records,
        ),
    )
    print(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path)
    source.add_argument("--source", type=Path)
    p.add_argument("--inventory", type=Path, help="Pinned JSONL manifest for --cache")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    p.add_argument("--timeout", type=int, default=120)
    a = p.parse_args()
    require(a.timeout > 0, "expected positive timeout")
    if a.source:
        if a.inventory:
            p.error("--inventory requires --cache")
        require(a.source.stat().st_size <= 32 * MIB, "oversized archive")
        result = recover(a.source.read_bytes(), a.output, a.timeout)
        print(json.dumps(result, indent=2))
        return int(result["status"] != "verified")
    benchmark(a.cache, a.output, a.jobs, a.timeout, a.inventory or INVENTORY)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
