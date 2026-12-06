"""Convert reviewed CAD inputs without executing source programs or opening source documents."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from collections import Counter

from .design import build, compare_shapes, metrics, resolve
from .fixtures import write_json

ROOT = Path(__file__).resolve().parents[1]


def read_shape(path):
    import cadquery as cq

    if path.suffix.lower() == ".brep":
        return cq.Shape.importBrep(str(path))
    if path.suffix.lower() not in (".step", ".stp"):
        raise ValueError("reference must be STEP or BREP")
    shapes = cq.importers.importStep(str(path)).vals()
    if len(shapes) != 1:
        raise ValueError("ambiguous STEP roots")
    return shapes[0]


def fingerprint(path):
    if not path.is_file() or path.stat().st_size > 128 * 1024**2:
        raise ValueError(f"missing or oversized input {path.name}")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def volume_change(a, b, ma, mb):
    """Prove only a large change. Close or uncertain volumes still need a Boolean."""
    import math
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps

    va, vb = ma["volume_mm3"], mb["volume_mm3"]
    if abs(va - vb) <= 0.01 * max(va, vb):
        return None
    adaptive = []
    errors = []
    for shape, ordinary in ((a, va), (b, vb)):
        props = GProp_GProps()
        error = BRepGProp.VolumeProperties_s(shape.wrapped, props, 1e-10)
        volume = props.Mass()
        if not (
            0 <= error <= 1e-6
            and math.isfinite(volume)
            and volume > 0
            and math.isclose(volume, ordinary, rel_tol=1e-3)
        ):
            return None
        adaptive.append(volume)
        errors.append(error)
    if abs(adaptive[0] - adaptive[1]) <= 0.01 * max(adaptive):
        return None
    return dict(
        status="different_volumes",
        ok=False,
        error="distinct volumes under both integrations",
        reference=ma,
        candidate=mb,
        adaptive_volumes_mm3=adaptive,
        adaptive_errors=errors,
        relative_difference=None,
    )


def convert(spec, base, out, record):

    if set(spec) - {
        "source",
        "reference",
        "edits",
        "license",
        "revision",
        "family",
        "partdesign",
        "snapshot",
        "solver_evidence",
    }:
        raise ValueError("unknown manifest fields")
    if type(spec.get("partdesign", False)) is not bool:
        raise ValueError("partdesign must be boolean")
    record["backend"] = "PartDesign" if spec.get("partdesign") else "Part"
    for key in ("source", "license", "revision", "family"):
        if key in spec and not isinstance(spec[key], str):
            raise ValueError(f"{key} must be a string")

    def external(name):
        path = (base / name).resolve()
        if path.is_relative_to(out.parent.resolve()):
            raise ValueError("inputs and references must be outside this run")
        return path

    source = external(spec["source"])
    record.update(
        source=str(spec["source"]),
        sha256=fingerprint(source),
        license=spec.get("license", "unknown"),
        revision=spec.get("revision"),
        family=spec.get("family"),
    )
    refs = []

    def reference(name):
        path = external(name)
        record.setdefault("references", []).append(dict(path=name, sha256=fingerprint(path)))
        return read_shape(path)

    record["stage"] = "extract"
    if source.suffix.lower() == ".fcstd":
        record["format"] = "freecad"
        from . import import_fc

        stored = out / "stored.brep"
        if type(spec.get("snapshot", False)) is not bool:
            raise ValueError("snapshot must be boolean")
        graph = import_fc.extract(source, stored, snapshot=spec.get("snapshot", False))
        if "solver_fallback" in graph["metadata"]:
            record["solver_fallback"] = graph["metadata"]["solver_fallback"]
        refs.append(("stored terminal", read_shape(stored)))
    elif source.suffix.lower() == ".py":
        record["format"] = "cadquery"
        from . import import_cq

        graph = import_cq.extract(source)
    else:
        raise ValueError("expected .FCStd or .py")
    if fingerprint(source) != record["sha256"]:
        raise ValueError("source changed during extraction")
    graph.update(
        schema="cadbench.solid/1", units="mm", frame="source XYZ", source_sha256=record["sha256"]
    )
    if any("solver" in n for n in graph["nodes"]):
        graph.update(
            schema="cadbench.solid/2", angle_units="degrees", solver_runtime="FreeCAD Sketcher"
        )
    from .spatial import OPS as spatial_ops

    if any(n["op"] in spatial_ops for n in graph["nodes"]):
        graph.update(schema="cadbench.solid/3", angle_units="degrees")
    if any(n["op"] == "fc_planes" for n in graph["nodes"]):
        live = graph["nodes"][0].get("live") is True
        graph.setdefault("metadata", {})["history_scope"] = (
            "original_constraints" if live else "profile_snapshot"
        )
        if live:
            graph["solver_runtime"] = "FreeCAD Sketcher"
    record["history_scope"] = graph.get("metadata", {}).get("history_scope", "translated")
    resolve(graph)
    write_json(out / "design.json", graph)
    record["operations"] = dict(Counter(n["op"] for n in graph["nodes"]))
    record["stage"] = "reference"
    if spec.get("reference"):
        refs.append(("supplied original", reference(spec["reference"])))
    edits = spec.get("edits", [])
    if not isinstance(edits, list) or len(edits) > 16:
        raise ValueError("expected up to 16 independent edits")
    for e in edits:
        if set(e) - {"set", "reference"} or not isinstance(e.get("set"), dict):
            raise ValueError("each edit requires set and optionally reference")
        resolve(graph, e["set"])
    edit_refs = [reference(e["reference"]) if e.get("reference") else None for e in edits]
    record["tested_patches"] = [e["set"] for e in edits]
    record["stage"] = "cadquery"
    baseline, code = build(graph)
    (out / "part.py").write_text(code)
    record["baseline"] = metrics(baseline)
    checks = record["checks"] = []

    def check(label, a, b, changed=False):
        result = None
        if changed and any(n["op"] in spatial_ops for n in graph["nodes"]):
            from .geometry import MM

            # Separated extrema already prove an edit changed the geometry.
            # Avoid unreliable intersections of crossing spline surfaces here.
            # Every equality target still requires the full Boolean comparison.
            ma, mb = metrics(a), metrics(b)
            delta = max(abs(x - y) for x, y in zip(ma["bounds_mm"], mb["bounds_mm"]))
            if delta > 100 * MM:
                result = dict(
                    status="different_bounds",
                    ok=False,
                    error="distinct absolute bounds",
                    max_bound_error_mm=delta,
                    reference=ma,
                    candidate=mb,
                    relative_difference=None,
                )
            elif any(n["op"] == "helix" for n in graph["nodes"]):
                # Pitch can change occupancy substantially without moving extrema.
                result = volume_change(a, b, ma, mb)
        if result is None:
            result = compare_shapes(a, b)
        result.update(
            check=label,
            expect_change=changed,
            passed=result["status"] != "inconclusive" and result["ok"] != changed,
        )
        checks.append(result)
        if result["status"] == "inconclusive":
            record["outcome"] = "inconclusive"
            raise ValueError(f"{label}: inconclusive comparison")
        if result["ok"] == changed:
            raise ValueError(
                f"{label}: " + ("edit did not change geometry" if changed else result["error"])
            )

    for label, shape in refs:
        check(label, shape, baseline)
    record["stage"] = "freecad"
    job = {k: graph[k] for k in ("parameters", "nodes", "final")}
    job["history_scope"] = record["history_scope"]
    job["partdesign"] = spec.get("partdesign", False)
    job["edits"] = [e["set"] for e in edits]
    write_json(out / "job.json", job)
    subprocess.run(
        [
            ROOT / "scripts/freecad-python",
            ROOT / "cadbench/rebuild_fc.py",
            out / "job.json",
            out / "native",
        ],
        check=True,
        env={**os.environ, "CADBENCH_PYTHON": sys.executable},
    )
    native = out / "native"
    check("reopened FreeCAD", baseline, read_shape(native / "part.step"))
    changes = [True] * len(edits)
    if spec.get("solver_evidence"):
        from .solver_evidence import audit

        if record["history_scope"] != "original_constraints":
            raise ValueError("source solver evidence requires a recovered sketch")
        record["stage"] = "constraint audit"
        evidence = external(spec["solver_evidence"])
        record["solver_evidence_sha256"] = fingerprint(evidence)
        report = json.loads(evidence.read_text())
        record["constraint_audit"] = audit(
            report,
            json.loads((native / "native.json").read_text()),
            record["sha256"],
            record.get("references", []),
            record["tested_patches"],
        )
        changes = [c["solid_changed"] for c in report["cases"][1:]]
    record["stage"] = "edits"
    for i, e in enumerate(edits):
        modified, _ = build(graph, e["set"])
        check(f"edit {i} propagation", baseline, modified, changes[i])
        check(f"edit {i} FreeCAD", modified, read_shape(native / f"edit-{i}.step"))
        if e.get("reference"):
            check(f"edit {i} independent", edit_refs[i], modified)
    verified = bool(edits) and all(e.get("reference") for e in edits)
    grade = ("A" if verified else "B") if refs else "C"
    if grade == "A" and record["history_scope"] == "profile_snapshot":
        grade = "B"
    if record["history_scope"] == "original_constraints":
        from .solver_schema import collapsed_profile

        sketches = json.loads((native / "native.json").read_text())["sketches"]
        record["sketches"] = sketches
        record["drivers"] = sorted(graph["parameters"])
        record["tested_drivers"] = sorted({k for e in edits for k in e["set"]})
        node = graph["nodes"][0]
        live = node["op"] == "fc_planes" and node.get("live")
        if grade == "A" and (
            (not live and collapsed_profile(node["solver"]))
            or "constraint_audit" not in record
            or len(sketches) != (len(node["steps"]) if live else 1)
            or not all(sk["fully_constrained"] for sk in sketches)
            or len(record["tested_drivers"]) < 2
            or record["tested_drivers"] != record["drivers"]
        ):
            grade = "B"
    record.update(
        stage="finished",
        outcome="rebuilt",
        grade=grade,
        source_match=bool(refs),
        independent_edits=verified,
        edits_tested=len(edits),
    )


def worker(out):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 * 1024**2, 256 * 1024**2))
    resource.setrlimit(resource.RLIMIT_AS, (12 * 1024**3, 12 * 1024**3))
    spec, base = json.loads((out / "request.json").read_text())
    record = dict(grade="D", outcome="rejected", stage="input", training_approved=False)
    try:
        convert(spec, Path(base), out, record)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
    write_json(out / "record.json", record)


def run_one(item):
    i, spec, base, root, timeout = item
    start = time.monotonic()
    out = root / f"{i:05d}"
    out.mkdir()
    write_json(out / "request.json", [spec, str(base)])
    env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "HOME", "LANG", "TMPDIR", "LD_LIBRARY_PATH"} or k.startswith("FREECAD_")
    }
    env.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONNOUSERSITE="1"
    )
    with (out / "worker.log").open("wb") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "cadbench.phase1", "--worker", str(out)],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = "timeout"
    if rc or not (out / "record.json").exists():
        row = dict(
            grade="D",
            outcome="inconclusive",
            stage="worker",
            training_approved=False,
            error=f"worker {rc}, see worker.log",
            source=spec.get("source"),
        )
    else:
        row = json.loads((out / "record.json").read_text())
    row.update(directory=out.name, seconds=round(time.monotonic() - start, 4))
    write_json(out / "record.json", row)
    return {k: v for k, v in row.items() if k not in {"checks", "baseline"}}


def run(specs, base, root, jobs=1, timeout=120):
    root = root.resolve()
    if not specs or any(not isinstance(x, dict) for x in specs):
        raise ValueError("expected nonempty list of manifest objects")
    root.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    tasks = [(i, s, base.resolve(), root, timeout) for i, s in enumerate(specs)]
    rows = []
    with (
        (root / "records.jsonl").open("w") as f,
        concurrent.futures.ThreadPoolExecutor(jobs) as pool,
    ):
        for row in pool.map(run_one, tasks):
            rows.append(row)
            print(json.dumps(row), file=f, flush=True)
    report = dict(
        total=len(rows),
        seconds=round(time.monotonic() - start, 3),
        grades=dict(Counter(r["grade"] for r in rows)),
        outcomes=dict(Counter(r["outcome"] for r in rows)),
    )
    for key in ("format", "family"):
        report[key] = {
            v: dict(Counter(r["grade"] for r in rows if (r.get(key) or "unknown") == v))
            for v in sorted({r.get(key) or "unknown" for r in rows})
        }
    write_json(root / "summary.json", report)
    print(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="?", type=Path, help="FCStd, Python or JSONL manifest")
    p.add_argument("--output", type=Path)
    p.add_argument("--reference", help="independent STEP/BREP for single source")
    p.add_argument(
        "--edit",
        action="append",
        type=json.loads,
        default=[],
        help='JSON such as {"set":{"w":80},"reference":"wide.step"}',
    )
    p.add_argument(
        "--partdesign",
        action="store_true",
        help="emit constrained sketches, pads and pockets for linear feature chains",
    )
    p.add_argument(
        "--snapshot",
        action="store_true",
        help="use saved curved profiles and freeze their original constraints (grade B ceiling)",
    )
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.worker:
        worker(a.worker)
        return 0
    if not a.source or not a.output or not 1 <= a.jobs <= 8 or a.timeout < 1:
        p.error("provide source, fresh --output, 1–8 jobs and positive timeout")
    if a.source.suffix.lower() == ".jsonl":
        if a.reference or a.edit:
            p.error("put references and edits in the manifest")
        specs = [json.loads(s) for s in a.source.read_text().splitlines() if s.strip()]
        base = a.source.parent
    else:
        specs = [dict(source=str(a.source), reference=a.reference, edits=a.edit)]
        base = Path.cwd()
    if a.snapshot:
        for spec in specs:
            spec["snapshot"] = True
    if a.partdesign:
        for spec in specs:
            spec["partdesign"] = True
    return int(bool(run(specs, base, a.output, a.jobs, a.timeout)["grades"].get("D")))


if __name__ == "__main__":
    raise SystemExit(main())
