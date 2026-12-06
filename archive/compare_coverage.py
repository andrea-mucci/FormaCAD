"""Paired Phase 1 coverage on the pinned inventory, followed by native rebuilds."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import coverage_survey, upstream_pilot
from .fixtures import write_json, write_rows
from .phase1 import ROOT, run


def sketch_edits(source, root):
    """Independent profiles transcribed from the two shipped CAM sketches."""
    import cadquery as cq

    if source.name == "test_holes00.fcstd":
        patches = [{"Pad_Length": 12}, {"Sketch_C8": 2.5}]
    elif source.name == "drill_test1.FCStd":
        patches = [{"Pad_Length": 7}, {"Sketch_C11": 1.2}]
    else:
        return []
    result = []
    for i, patch in enumerate(patches):
        if source.name == "test_holes00.fcstd":
            height = patch.get("Pad_Length", 10)
            stock = cq.Solid.makeBox(100, 10, height, (0, -5, -height))
            holes = [(10 * n, 0, patch.get("Sketch_C8", 2) if n == 2 else n) for n in range(1, 10)]
        else:
            height = patch.get("Pad_Length", 5)
            stock = cq.Solid.makeBox(5, 5, height)
            holes = [(1, 1, patch.get("Sketch_C11", 1)), (1.5, 3.75, 2), (3.25, 1.75, 3)]
        for x, y, d in holes:
            stock = stock.cut(cq.Solid.makeCylinder(d / 2, 2 * height + 2, (x, y, -height - 1)))
        name = f"{source.stem}-edited-{i}.brep"
        stock.exportBrep(str(root / name))
        result.append(dict(set=patch, reference=name))
    return result


def paired(before, after):
    if before["inventory_sha256"] != after["inventory_sha256"]:
        raise ValueError("different inventories")

    def index(report):
        return {
            (r["source"], r["path"], r["sha256"]): r["status"] == "translated"
            for r in report["records"]
        }

    a, b = index(before), index(after)
    if a.keys() != b.keys() or len(a) != len(before["records"]) or len(b) != len(after["records"]):
        raise ValueError("mismatched source identities")
    groups = {}
    for kind in ("freecad", "cadquery", "all"):
        keys = [k for k in a if k[0] == kind or kind == "all"]
        groups[kind] = dict(
            total=len(keys),
            before=sum(a[k] for k in keys),
            after=sum(b[k] for k in keys),
            gained=[k[1] for k in keys if b[k] and not a[k]],
            lost=[k[1] for k in keys if a[k] and not b[k]],
        )
    return groups


def geometry_groups(root, records):
    """Group coincident solids, retaining distinct source histories in the report."""
    from .design import compare_shapes, metrics
    from .geometry import MM
    from .phase1 import read_shape

    groups = []
    for i, r in enumerate(records):
        if r["grade"] not in ("A", "B"):
            continue
        solid = read_shape(root / "converted" / f"{i:05d}" / "native/part.step")
        bounds = metrics(solid)["bounds_mm"]
        for other, box, paths in groups:
            if any(abs(a - b) > MM for a, b in zip(bounds, box)):
                continue
            check = compare_shapes(other, solid)
            if check["status"] == "inconclusive":
                raise ValueError("cannot determine duplicate geometry")
            if check["ok"]:
                paths.append(r["path"])
                break
        else:
            groups.append((solid, bounds, [r["path"]]))
    return [paths for _, _, paths in groups]


def benchmark(roots, root, jobs):
    from . import (
        cq_references,
        fc_references,
        curve_references,
        solver_references,
        turning_references,
        sections_refs,
        sweeps_refs,
        inclined_refs,
        branch_refs,
        fc_planes_refs,
    )

    root.mkdir(parents=True, exist_ok=False)
    previous = ROOT / "results/phase1-spatial"
    baseline = json.loads((previous / "coverage.json").read_text())
    old_grades = {
        (r["source"], r["path"]): r["grade"]
        for r in json.loads((previous / "comparison.json").read_text())["records"]
    }
    current = coverage_survey.survey(ROOT / "results/sources/inventory.jsonl", roots)
    write_json(root / "coverage.json", current)
    groups = paired(baseline, current)
    examples = roots["cadquery"]
    originals, _ = upstream_pilot.prepare(examples, root)
    refs = {
        Path(s["source"]).name: s
        for s in originals
        + cq_references.cases(examples, root)
        + curve_references.cases(examples, root)
        + sections_refs.cases(examples, root)
        + sweeps_refs.cases(examples, root)
        + inclined_refs.cases(examples, root)
        + branch_refs.cases(examples, root)
    }
    translated = [r for r in current["records"] if r["status"] == "translated"]
    specs = []
    for r in translated:
        source = (roots[r["source"]] / r["path"]).resolve()
        if r["source"] == "cadquery":
            spec = refs.get(source.name, {}) | dict(source=str(source))
        else:
            patches = (
                sketch_edits(source, root)
                or fc_references.edits(source, root)
                or fc_planes_refs.edits(source, root)
                or (
                    turning_references.edits(source, root)
                    if r.get("history_scope") == "profile_snapshot"
                    else solver_references.edits(source, root)
                )
            )
            spec = dict(
                source=str(source),
                edits=patches,
                partdesign=source.name in ("test_holes00.fcstd", "drill_test1.FCStd"),
            )
            if r.get("history_scope") == "original_constraints":
                proof = root / f"solver-{r['sha256'][:16]}.json"
                cases = json.loads(proof.read_text())["cases"]
                spec.update(reference=cases[0]["reference"], solver_evidence=proof.name)
        specs.append(spec)
    write_rows(root / "manifest.jsonl", specs)
    run(specs, root, root / "converted", jobs, timeout=1500)
    return summarize(root, translated, groups, current, old_grades)


def summarize(root, translated, groups, current, old_grades):
    evidence = []
    for i, r in enumerate(translated):
        out = root / "converted" / f"{i:05d}"
        row = json.loads((out / "record.json").read_text())
        if row.get("sha256") != r["sha256"]:
            raise ValueError(f"source changed: {r['path']}")
        checks = row.get("checks", [])
        info = {
            k: row[k]
            for k in (
                "grade",
                "drivers",
                "tested_drivers",
                "sketches",
                "constraint_audit",
                "solver_evidence_sha256",
                "solver_fallback",
                "history_scope",
                "independent_edits",
                "stage",
                "backend",
                "error",
                "tested_patches",
                "references",
                "training_approved",
                "operations",
            )
            if k in row
        }
        for ref in info.get("references", []):
            ref["path"] = Path(ref["path"]).name
        evidence.append(
            dict(
                source=r["source"],
                path=r["path"],
                previous_grade=old_grades.get((r["source"], r["path"])),
                sha256=r["sha256"],
                **info,
                bounds_only_change_checks=sum(c["status"] == "different_bounds" for c in checks),
                volume_only_change_checks=sum(c["status"] == "different_volumes" for c in checks),
                checks=len(checks),
                passed=sum(c["passed"] for c in checks),
                max_equal_relative_difference=max(
                    (
                        c["relative_difference"]
                        for c in checks
                        if not c["expect_change"] and c["relative_difference"] is not None
                    ),
                    default=None,
                ),
            )
        )
    for kind, group in groups.items():
        rows = [r for r in evidence if kind == "all" or r["source"] == kind]
        group["grades"] = dict(Counter(r["grade"] for r in rows))
        group["previous_grades"] = dict(
            Counter(r["previous_grade"] for r in rows if r["previous_grade"] is not None)
        )
        group["upgraded"] = [
            r["path"] for r in rows if r["grade"] == "A" and r["previous_grade"] == "B"
        ]
        group["regressed"] = [
            r["path"]
            for r in rows
            if r["previous_grade"] in ("A", "B") and r["grade"] > r["previous_grade"]
        ]
        group["new_matches"] = [
            r["path"] for r in rows if r["previous_grade"] is None and r["grade"] in ("A", "B")
        ]
        group["matched"] = sum(r["grade"] in ("A", "B") for r in rows)
        group["verified_edits"] = sum(len(r["tested_patches"]) for r in rows if r["grade"] == "A")
        group["snapshot_edits"] = sum(
            len(r["tested_patches"])
            for r in rows
            if r.get("history_scope") == "profile_snapshot" and r.get("independent_edits")
        )
        group["snapshots"] = sum(
            r.get("history_scope") == "profile_snapshot" and r["grade"] == "B" for r in rows
        )
    report = dict(
        baseline_commit="dca9684",
        inventory_sha256=current["inventory_sha256"],
        groups=groups,
        matching_nominal_geometry=geometry_groups(root, evidence),
        scope="Pinned related examples. The benchmark recomputes hash-verified copies of eligible FreeCAD histories in the original solver. It checks recovered relations, dimensions and edited solids. Other references follow the prior benchmark. Grade A covers tested edits only. No training approval.",
        records=evidence,
    )
    write_json(root / "comparison.json", report)
    print(json.dumps(groups, indent=2))
    return int(
        bool(
            groups["all"]["regressed"] or groups["all"]["lost"] or groups["all"]["grades"].get("D")
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("freecad", "cadquery", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    a = p.parse_args()
    return benchmark(
        dict(freecad=a.freecad.resolve(), cadquery=a.cadquery.resolve()), a.output.resolve(), a.jobs
    )


if __name__ == "__main__":
    raise SystemExit(main())
