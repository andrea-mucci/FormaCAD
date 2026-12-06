"""Batch editable FreeCAD exports and check their reopened geometry via STEP."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from .design import build, compare_shapes, resolve
from .fixtures import write_json, write_rows
from .phase1 import read_shape, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def graph_digest(graph):
    return hashlib.sha256(
        json.dumps(graph, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def prepare(row, folder, refs):
    graph = row["graph"]
    edits = row.get("edits", [])
    require(isinstance(edits, list), "expected edits list")
    require(
        all(n["op"] in ("box", "cylinder", "cut", "union") for n in graph["nodes"]),
        "unsupported hybrid operation",
    )
    _, program = resolve(graph)
    for patch in edits:
        resolve(graph, patch)
    if refs is not None:
        require(len(row["brep_sha256"]) == len(edits) + 1, "missing reference hashes")
        if "graph_sha256" in row:
            require(graph_digest(graph) == row["graph_sha256"], "changed reference graph")
    job = {k: graph[k] for k in ("nodes", "parameters", "final")}
    job["edits"] = edits
    (folder / "part.py").write_text(program)
    write_json(folder / "design.json", graph)
    return job


def reference(row, refs, i, patch):
    if refs is None:
        return build(row["graph"], patch or None)[0]
    path = refs / row["id"] / ("nominal.brep" if i == 0 else f"edit-{i - 1}.brep")
    require(fingerprint(path) == row["brep_sha256"][i], "changed reference BREP")
    return read_shape(path)


def check(row, folder, refs, result):
    failure = folder / "native-error.json"
    if failure.is_file():
        raise ValueError(json.loads(failure.read_text())["error"])
    native = json.loads((folder / "native.json").read_text())
    result.update(
        freecad=native["freecad"],
        occt=native["occt"],
        native_sha256=fingerprint(folder / "part.FCStd"),
        program_sha256=fingerprint(folder / "part.py"),
    )
    baseline = None
    patches = [{}, *row.get("edits", [])]
    for i, (probe, patch) in enumerate(zip(native["probes"], patches, strict=True)):
        name = "part.step" if i == 0 else f"edit-{i - 1}.step"
        require(probe["step"] == name and probe["edit"] == patch, "wrong native probe")
        target = reference(row, refs, i, patch)
        shape = read_shape(folder / name)
        require(
            math.isclose(shape.Volume(), probe["volume_mm3"], rel_tol=1e-6),
            "STEP changed reopened native volume",
        )
        match = compare_shapes(target, shape)
        require(match["ok"], f"{name}: {match['error']}")
        if i == 0:
            baseline = shape
        elif math.isclose(shape.Volume(), baseline.Volume(), rel_tol=1e-6):
            require(
                compare_shapes(baseline, shape)["status"] == "fail", "no conclusive geometric edit"
            )
        result["checks"].append(
            dict(
                step=name,
                sha256=fingerprint(folder / name),
                edit=patch,
                relative_difference=match["relative_difference"],
                max_bound_error_mm=match["max_bound_error_mm"],
                volume_mm3=probe["volume_mm3"],
            )
        )
    result["ok"] = True


def native_batch(manifest, timeout):
    with manifest.with_suffix(".log").open("wb") as log:
        proc = subprocess.Popen(
            [
                ROOT / "scripts/freecad-python",
                Path(__file__).with_name("hybrid_native_fc.py"),
                manifest,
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
            return "native batch timeout"
        return f"native batch exited {rc}" if rc else None


def batch(task):
    rows, out, refs, index, timeout, single = task
    manifest = out / f"batch-{index:05d}.jsonl"
    jobs = []
    results = []

    def location(row):
        return out if single else out / row["id"]

    for row in rows:
        folder = location(row)
        if not single:
            folder.mkdir()
        result = dict(
            id=row["id"],
            ok=False,
            checks=[],
            reference="verified input BREP" if refs is not None else "design.build",
        )
        results.append(result)
        try:
            result["graph_sha256"] = graph_digest(row["graph"])
            job = prepare(row, folder, refs)
            jobs.append(dict(id="." if single else row["id"], job=job))
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"[:300]
    failure = None
    if jobs:
        write_rows(manifest, jobs)
        failure = native_batch(manifest, timeout)
    for row, result in zip(rows, results, strict=True):
        folder = location(row)
        if "error" not in result:
            try:
                if failure and not (folder / "native.json").exists():
                    raise ValueError(failure)
                check(row, folder, refs, result)
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}".replace(str(out), "<run>")[:300]
        write_json(folder / "result.json", result)
    return results


def export(graph, out, edits=()):
    """Write one editable document and STEP states into a fresh directory. Check ok."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    row = dict(id="part", graph=graph, edits=list(edits))
    return batch(([row], out, None, 0, 180, True))[0]


def worker():
    # Parallelize documents rather than oversubscribing each small Boolean.
    from OCP.OSD import OSD_Parallel, OSD_ThreadPool

    OSD_Parallel.SetUseOcctThreads_s(True)
    OSD_ThreadPool.DefaultPool_s().Init(1)


def run(rows, out, jobs=2, refs=None, batch_size=20, timeout=600):
    rows = list(rows)
    ids = [r["id"] for r in rows]
    require(
        ids
        and all(
            isinstance(i, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", i) for i in ids
        ),
        "expected safe nonempty IDs",
    )
    require(len(set(ids)) == len(ids), "duplicate ID")
    require(
        1 <= jobs <= 12 and 1 <= batch_size <= 100 and timeout > 0, "invalid execution settings"
    )
    out = Path(out).resolve()
    refs = Path(refs).resolve() if refs is not None else None
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    tasks = [
        (rows[i : i + batch_size], out, refs, i // batch_size, timeout, False)
        for i in range(0, len(rows), batch_size)
    ]
    records = []
    with (
        ProcessPoolExecutor(jobs, initializer=worker) as pool,
        (out / "records.jsonl").open("w") as stream,
    ):
        for items in pool.map(batch, tasks):
            for r in items:
                print(json.dumps(r, sort_keys=True, allow_nan=False), file=stream)
            stream.flush()
            records.extend(items)
            print(f"{len(records)}/{len(rows)} verified or rejected", flush=True)
    passed = [r for r in records if r["ok"]]
    checks = [c for r in passed for c in r["checks"]]
    summary = dict(
        total=len(rows),
        passed=len(passed),
        failed=len(records) - len(passed),
        checks=len(checks),
        edits=len(checks) - len(passed),
        jobs=jobs,
        batch_size=batch_size,
        timeout_seconds=timeout,
        seconds=round(time.monotonic() - start, 3),
        records_sha256=fingerprint(out / "records.jsonl"),
        max_relative_difference=max((c["relative_difference"] for c in checks), default=None),
        max_bound_error_mm=max((c["max_bound_error_mm"] for c in checks), default=None),
        reference="verified input BREP" if refs is not None else "design.build",
        freecad=sorted({r["freecad"] for r in passed}),
        occt=sorted({r["occt"] for r in passed}),
    )
    write_json(out / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--refs", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--timeout", type=int, default=600, help="seconds per native batch")
    a = p.parse_args()
    result = run(
        map(json.loads, a.input.read_text().splitlines()),
        a.output,
        a.jobs,
        a.refs,
        a.batch_size,
        a.timeout,
    )
    print(json.dumps(result, indent=2))
    return int(result["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
