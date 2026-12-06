"""Fetch a pinned independent CAD sample and measure single-solid conversion."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import urlopen

REPO = "FreeCAD/FreeCAD-library"
REV = "abe9eaf5243196137c68b25dda740b30dae6a423"
CQ_REPO = "CadQuery/cadquery-contrib"
CQ_REV = "60e7f79b410166c44b06373b1a42e135be370ef6"
HOLDOUT_REPO = "SnakeOilXY/SnakeOil-XY"
HOLDOUT_REV = "a98641cf6d199b7557ccc511e57664eac0d34243"
ROOT = Path(__file__).resolve().parents[1]
TK_REPO = "normandc/Lulzbot-TK-0"
TK_REV = "1f3f0d3aaa96b30c45b7262d65a94575db21eac0"
FAMILIES = (
    "Architectural Parts/Doors",
    "Architectural Parts/Windows",
    "Electrical Parts/Motors",
    "Electrical Parts/Servos",
    "Electronics Parts/Connectors",
    "Electronics Parts/Headers",
    "Electronics Parts/IC",
    "HVAC/Ducts",
    "Logistics/Shipping Containers",
    "Mechanical Parts/Bearings",
    "Mechanical Parts/Chains",
    "Mechanical Parts/Enclosures",
    "Mechanical Parts/Fasteners",
    "Mechanical Parts/Mountings",
    "Mechanical Parts/Profiles EN",
    "Computing/SingleBoardComputers",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def select(tree, limit=16):
    if tree.get("truncated") or tree.get("sha") != REV:
        raise ValueError("wrong or incomplete repository tree")
    selected = []
    for family in FAMILIES:
        candidates = [
            r
            for r in tree["tree"]
            if r["type"] == "blob"
            and r.get("mode") in ("100644", "100755")
            and r["path"].startswith(family + "/")
            and r["path"].lower().endswith(".fcstd")
            and 0 < r["size"] <= 2_000_000
        ]
        for r in sorted(candidates, key=lambda r: digest(r["path"].encode()))[:limit]:
            selected.append(
                dict(
                    source="freecad",
                    family=family,
                    path=r["path"],
                    git_blob=r["sha"],
                    bytes=r["size"],
                    revision=REV,
                    repository=REPO,
                    repository_license="CC-BY-3.0",
                    training_approved=False,
                )
            )
    return selected


def download(url, limit):
    for i in range(3):
        try:
            with urlopen(url, timeout=40) as stream:
                data = stream.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("download exceeds size limit")
                return data
        except OSError:
            if i == 2:
                raise
            time.sleep(2**i)


def select_cq(tree):
    if tree.get("truncated") or tree.get("sha") != CQ_REV:
        raise ValueError("wrong or incomplete CadQuery tree")
    return [
        dict(
            source="cadquery",
            family="contributed examples",
            path=r["path"],
            git_blob=r["sha"],
            bytes=r["size"],
            revision=CQ_REV,
            repository=CQ_REPO,
            repository_license="MIT",
            training_approved=False,
        )
        for r in sorted(tree["tree"], key=lambda row: row["path"])
        if r["type"] == "blob"
        and r.get("mode") in ("100644", "100755")
        and r["path"].startswith("examples/")
        and r["path"].endswith(".py")
        and 0 < r["size"] <= 2_000_000
    ]


def select_holdout(tree, limit=50):
    """Freeze by path before inspecting any conversion outcomes."""
    return printer_sample(tree, HOLDOUT_REPO, HOLDOUT_REV, "GPL-3.0 repository label", limit)


def printer_sample(tree, repo, rev, license_label, limit=None):
    if tree.get("truncated") or tree.get("sha") != rev:
        raise ValueError("wrong or incomplete holdout tree")
    eligible = [
        r
        for r in tree["tree"]
        if r["type"] == "blob"
        and r.get("mode") in ("100644", "100755")
        and r["path"].lower().endswith(".fcstd")
        and 0 < r["size"] <= 2_000_000
    ]
    return [
        dict(
            source="freecad",
            family="printer project",
            path=r["path"],
            git_blob=r["sha"],
            bytes=r["size"],
            revision=rev,
            repository=repo,
            repository_license=license_label,
            training_approved=False,
        )
        for r in sorted(eligible, key=lambda r: digest(r["path"].encode()))[:limit]
    ]


def fetch(cache, entries, offline=False):
    from .fixtures import write_rows

    cache.mkdir(parents=True, exist_ok=True)
    if not entries:
        raise ValueError("empty repository sample")

    def one(r):
        import re

        if (
            not re.fullmatch("[0-9a-f]{40}", r["git_blob"])
            or (r["repository"], r["revision"])
            not in {(REPO, REV), (CQ_REPO, CQ_REV), (HOLDOUT_REPO, HOLDOUT_REV), (TK_REPO, TK_REV)}
            or ".." in Path(r["path"]).parts
            or not 0 < r["bytes"] <= 2_000_000
        ):
            raise ValueError("invalid inventory entry")
        target = cache / r["git_blob"]
        if offline and not target.is_file():
            raise ValueError("incomplete source cache")
        if target.exists() and target.stat().st_size != r["bytes"]:
            raise ValueError("incorrect cached file size")
        data = (
            target.read_bytes()
            if target.exists()
            else download(
                f"https://raw.githubusercontent.com/{r['repository']}/{r['revision']}/"
                + quote(r["path"]),
                r["bytes"],
            )
        )
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if len(data) != r["bytes"] or blob != r["git_blob"]:
            raise ValueError(f"invalid Git object for {r['path']}")
        if r.get("sha256", digest(data)) != digest(data):
            raise ValueError("SHA-256 mismatch")
        if not target.exists():
            target.write_bytes(data)
        return dict(r, sha256=digest(data))

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(one, entries))
    write_rows(cache / "inventory.jsonl", rows)
    print("verified", len(rows))


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def distinct(rows, prior):
    seen = {}
    for r in rows:
        h = r["sha256"]
        if h in prior:
            yield r, "overlap", prior[h]
        elif h in seen:
            yield r, "duplicate", seen[h]
        else:
            seen[h] = r["path"]
            yield r, "evaluate", None


def prepare(cache, root, reviewed_edits=False):
    from .fixtures import write_rows

    inventory = cache / "inventory.jsonl"
    prior = {r["sha256"]: r["path"] for r in read_rows(ROOT / "results/sources/inventory.jsonl")}
    root.mkdir(parents=True, exist_ok=False)
    (root / "inputs").mkdir()
    (root / "inventory.jsonl").write_bytes(inventory.read_bytes())
    specs = []
    for row, action, _ in distinct(read_rows(inventory), prior):
        if action != "evaluate":
            continue
        path = (
            root
            / "inputs"
            / (str(len(specs)) + (".FCStd" if row["source"] == "freecad" else ".py"))
        )
        data = (cache / row["git_blob"]).read_bytes()
        if digest(data) != row["sha256"] or len(data) != row["bytes"]:
            raise ValueError("source cache changed")
        path.write_bytes(data)
        spec = dict(source=str(path.resolve()), family=row["family"], revision=row["revision"])
        if reviewed_edits and row["source"] == "cadquery":
            from .contrib_refs import evidence

            spec.update(evidence(row, root.resolve()))
        specs.append(spec)
    write_rows(root / "manifest.jsonl", specs)
    return specs


def document_info(path):
    """Record inventory diagnostics without loading source documents in FreeCAD."""
    from xml.etree import ElementTree as ET
    from zipfile import BadZipFile, ZipFile
    from .import_fc import _read, MIB

    try:
        with ZipFile(path) as z:
            xml = _read(z, "Document.xml", 8 * MIB)
        text = xml.decode("utf-8-sig")
        if "\0" in text or "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
            raise ValueError("unsupported XML declaration")
        doc = ET.fromstring(text)
        lic = doc.find("Properties/Property[@name='License']/String")
        return dict(
            document_sha256=digest(xml),
            declared_license=lic.get("value", "")[:120] if lic is not None else "",
            object_types=dict(
                Counter(r.get("type", "unknown") for r in doc.findall("Objects/Object"))
            ),
        )
    except (BadZipFile, KeyError, ValueError, ET.ParseError, RuntimeError) as exc:
        return dict(metadata_error=type(exc).__name__)


def counts(rows):
    return dict(
        evaluated=len(rows),
        translated=sum(r["translated"] for r in rows),
        reference_matches=sum(r["grade"] in ("A", "B") for r in rows),
        unreferenced_rebuilds=sum(r["grade"] == "C" for r in rows),
        failed=sum(r["grade"] == "D" for r in rows),
        both_exports_verified=sum(r.get("both_exports_verified", False) for r in rows),
        stages=dict(Counter(r["stage"] for r in rows)),
    )


def code_digest():
    # Track the implementation that produced the scores, excluding this runner.
    files = [p for p in sorted((ROOT / "cadbench").glob("*.py")) if p.name != "corpus.py"]
    files.extend(sorted((ROOT / "formacad").rglob("*.py")))
    files.append(ROOT / "scripts/freecad-python")
    return digest(
        b"".join(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest() for p in files)
    )


def summarize(root, jobs=1):
    from concurrent.futures import ProcessPoolExecutor
    from .compare_coverage import geometry_groups
    from .roundtrip import verify_pair
    from .fixtures import write_json

    inventory = root / "inventory.jsonl"
    baseline = ROOT / "results/sources/inventory.jsonl"
    prior = {r["sha256"]: r["path"] for r in read_rows(baseline)}
    rows = []
    excluded = []
    specs = read_rows(root / "manifest.jsonl")
    for r, action, other in distinct(read_rows(inventory), prior):
        if action != "evaluate":
            excluded.append(dict(path=r["path"], reason=action, matches=other))
            continue
        i = len(rows)
        d = root / "converted" / f"{i:05d}"
        rec = json.loads((d / "record.json").read_text())
        source = Path(specs[i]["source"])
        if (
            digest(source.read_bytes()) != r["sha256"]
            or rec.get("sha256", r["sha256"]) != r["sha256"]
        ):
            raise ValueError("input differs from inventory")
        row = dict(
            path=r["path"],
            source=r["source"],
            family=r["family"],
            sha256=r["sha256"],
            training_approved=False,
            stage=rec["stage"],
            grade=rec["grade"],
            translated=(d / "design.json").exists(),
            outcome=rec["outcome"],
        )
        if r["source"] == "freecad":
            row.update(document_info(source))
        if "error" in rec:
            row["error"] = " ".join(rec["error"].replace(str(root), "<run>").split())[:240]
        if rec["grade"] in ("A", "B"):
            edits = specs[i].get("edits", [])
            if rec["grade"] == "A" and (
                not rec.get("independent_edits")
                or not edits
                or any(not e.get("reference") for e in edits)
            ):
                raise ValueError("missing independent edit evidence")
            row.update(
                history_scope=rec.get("history_scope"),
                operations=rec.get("operations"),
                tested_patches=rec.get("tested_patches", []),
                reference_sha256=[v["sha256"] for v in rec.get("references", [])],
            )
            checks = rec["checks"]
            if len(checks) != 2 + 3 * len(edits) or not all(c["passed"] for c in checks):
                raise ValueError("incomplete nominal evidence")
            row.update(
                checks=[
                    dict(
                        label=c["check"],
                        status=c["status"],
                        relative_difference=c["relative_difference"],
                    )
                    for c in checks
                ]
            )
        rows.append(row)
    if len(specs) != len(rows):
        raise ValueError("manifest length mismatch")

    tasks = [(root, i, specs[i]) for i, r in enumerate(rows) if r["grade"] in ("A", "B")]

    def record(results):
        for (_, i, spec), replay in zip(tasks, results, strict=True):
            rows[i]["exports"] = [
                {k: v for k, v in item.items() if k != "source"} for item in replay
            ]
            rows[i]["both_exports_verified"] = len(replay) == 2 and all(
                x["ok"] and x["passed"] == 1 + len(spec.get("edits", [])) for x in replay
            )

    if jobs == 1:
        record(map(verify_pair, tasks))
    else:
        with ProcessPoolExecutor(jobs) as pool:
            record(pool.map(verify_pair, tasks))

    def group(field):
        return {
            k: counts([r for r in rows if r[field] == k]) for k in sorted({r[field] for r in rows})
        }

    docs = {}
    for r in rows:
        if "document_sha256" in r:
            docs.setdefault(r["document_sha256"], []).append(r["path"])
    report = dict(
        scope="Single solids only. Count A/B matches with both exports verified. A requires reference-backed edits. Reviewed CadQuery references are separately authored. No training approval.",
        inventory_sha256=digest(inventory.read_bytes()),
        prior_inventory_sha256=digest(baseline.read_bytes()),
        implementation_sha256=code_digest(),
        by_source=group("source"),
        by_family=group("family"),
        excluded=excluded,
        repeated_document_xml=[paths for paths in docs.values() if len(paths) > 1],
        coincident_nominal_groups=geometry_groups(root, rows),
        records=rows,
    )
    write_json(root / "report.json", report)
    print(json.dumps(report["by_source"], indent=2))


def scene_survey(root):
    """Probe static recognition separately, without rebuilding or opening source scenes."""
    from tempfile import TemporaryDirectory
    from xml.etree import ElementTree as ET
    from zipfile import BadZipFile
    from .fixtures import write_json
    from .scenes import cq_scene, rigid

    report = json.loads((root / "report.json").read_text())
    rows = []
    for r, spec in zip(report["records"], read_rows(root / "manifest.jsonl"), strict=True):
        path = Path(spec["source"])
        raw = path.read_bytes()
        if digest(raw) != r["sha256"]:
            raise ValueError("scene input changed")
        row = {k: r[k] for k in ("source", "path", "sha256", "training_approved")}
        try:
            with TemporaryDirectory() as tmp:
                if r["source"] == "freecad":
                    if "metadata_error" in r:
                        raise ValueError("unsupported document metadata")
                    scene = rigid(path, Path(tmp))
                else:
                    scene = cq_scene(raw)
            row.update(translated=True, kind=scene["kind"], parts=len(scene["parts"]))
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            IndexError,
            SyntaxError,
            ET.ParseError,
            BadZipFile,
            RecursionError,
        ) as exc:
            row.update(translated=False, error=" ".join(str(exc).split())[:200])
        rows.append(row)
    totals = {}
    for kind in sorted({r["source"] for r in rows}):
        sample = [r for r in rows if r["source"] == kind]
        totals[kind] = dict(evaluated=len(sample), translated=sum(r["translated"] for r in sample))
    write_json(
        root / "scenes.json",
        dict(
            scope="Static scene recognition across the entire independent inventory, including single parts. No geometry, placement or edit claims.",
            inventory_sha256=report["inventory_sha256"],
            implementation_sha256=code_digest(),
            by_source=totals,
            records=rows,
        ),
    )
    print("Static scene recognition", totals)


def companion_checks(cache, root, entries, offline):
    """Compare accepted reconstructions with separately published upstream STEP exports."""
    from .design import compare_shapes
    from .fixtures import write_json
    from .phase1 import read_shape

    fetch(cache, entries, offline=offline)
    report = json.loads((root / "report.json").read_text())
    sources = {r["path"]: (i, r) for i, r in enumerate(report["records"])}
    rows = []
    for item in read_rows(cache / "inventory.jsonl"):
        i, r = sources[item["for_path"]]
        row = dict(
            path=r["path"],
            reference=item["path"],
            sha256=item["sha256"],
            training_approved=False,
            passed=False,
        )
        if r["grade"] not in ("A", "B"):
            row.update(reason="source did not pass nominal checks")
        else:
            step = root / f"companion-{i}.step"
            data = (cache / item["git_blob"]).read_bytes()
            if digest(data) != item["sha256"]:
                raise ValueError("companion changed")
            step.write_bytes(data)
            actual = root / "converted" / f"{i:05d}" / "native/part.step"
            check = compare_shapes(read_shape(step), read_shape(actual))
            row.update(
                passed=check["ok"],
                status=check["status"],
                relative_difference=check["relative_difference"],
            )
        rows.append(row)
    write_json(
        root / "companions.json",
        dict(
            scope="Additional nominal check on the four baseline matches with a same-name sibling STEP. No edit evidence or additional inputs.",
            inventory_sha256=report["inventory_sha256"],
            passed=sum(r["passed"] for r in rows),
            records=rows,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--inventory", type=Path, default=ROOT / "results/phase1-corpus/inventory.jsonl"
    )
    parser.add_argument(
        "--resample",
        action="store_true",
        help="derive inventory again from pinned repository trees",
    )
    parser.add_argument(
        "--offline", action="store_true", help="require all objects in the local cache"
    )
    parser.add_argument(
        "--reviewed-edits",
        action="store_true",
        help="attach separately authored references to recognized contributed examples",
    )
    parser.add_argument("--scenes", action="store_true", help="also probe static scene extraction")
    parser.add_argument(
        "--companions", action="store_true", help="also compare pinned upstream STEP companions"
    )
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    parser.add_argument("--timeout", type=int, default=420, help="seconds per conversion worker")
    a = parser.parse_args()
    if a.timeout < 1:
        parser.error("positive timeout required")
    from .phase1 import run

    if a.resample:
        if a.offline:
            parser.error("--resample needs repository trees online")

        def tree(repo, rev):
            return json.loads(
                download(
                    f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1", 32 * 1024**2
                )
            )

        entries = select(tree(REPO, REV)) + select_cq(tree(CQ_REPO, CQ_REV))
    else:
        entries = read_rows(a.inventory)
    fetch(a.cache, entries, offline=a.offline)
    root = a.output.resolve()
    specs = prepare(a.cache, root, a.reviewed_edits)
    version = code_digest()
    run(specs, root, root / "converted", jobs=a.jobs, timeout=a.timeout)
    summarize(root, a.jobs)
    if a.scenes:
        scene_survey(root)
    if a.companions:
        companion_checks(
            a.cache / "companions",
            root,
            read_rows(ROOT / "results/phase1-corpus/companions.jsonl"),
            a.offline,
        )
    if version != code_digest():
        raise RuntimeError("implementation changed during evaluation")


if __name__ == "__main__":
    main()
