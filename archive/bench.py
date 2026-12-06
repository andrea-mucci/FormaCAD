"""Run headless native construction, STEP interchange and two independent build paths."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import statistics
import subprocess
import time
from datetime import datetime, timezone

from .fixtures import generate, write_rows, write_json
from .host import info, rss

ROOT = Path(__file__).resolve().parents[1]


def usage():
    return sum(
        r.ru_utime + r.ru_stime
        for r in (resource.getrusage(k) for k in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    )


def describe(values):
    values = sorted(values)
    if not values:
        return {}
    return dict(
        mean=statistics.mean(values),
        median=statistics.median(values),
        p95=values[(95 * len(values) - 1) // 100],
    )


def summarize(rows):
    good = sum(r["ok"] for r in rows)
    return dict(
        attempted=len(rows),
        accepted=good,
        acceptance=good / len(rows),
        wall_seconds=describe([r["seconds"] for r in rows]),
        artifact_bytes=describe([r["bytes"] for r in rows]),
        by_backend={
            k: dict(
                accepted=sum(r.get(k, {}).get("ok", False) for r in rows),
                seconds=describe([r[k]["seconds"] for r in rows if k in r and "seconds" in r[k]]),
            )
            for k in ("freecad", "cadquery", "occt")
        },
    )


def check(row, native, folder):
    import cadquery as cq
    from .geometry import build, validate, compare

    start = time.perf_counter()
    key = row["id"]
    result = dict(id=key, kind=row["kind"], ok=False, freecad=dict(native))
    shapes = {}
    for backend in ("freecad", "cadquery", "occt"):
        t = time.perf_counter()
        item = result.setdefault(backend, {})
        try:
            if backend == "freecad":
                if not native.get("ok"):
                    continue
                shapes[backend] = cq.importers.importStep(str(folder / f"{key}.step")).val()
            else:
                shapes[backend] = build(row, backend)
            item.update(validate(row, shapes[backend]))
        except Exception as e:
            item.update(ok=False, error=repr(e))
        finally:
            item["seconds"] = item.get("seconds", 0) + time.perf_counter() - t
    if all(result[b].get("ok") for b in ("freecad", "cadquery", "occt")):
        result["comparisons"] = {
            b: compare(shapes["occt"], shapes[b]) for b in ("freecad", "cadquery")
        }
        result["ok"] = all(c["ok"] for c in result["comparisons"].values())
    result["bytes"] = sum(
        p.stat().st_size for p in [folder / f"{key}.step", folder / f"{key}.FCStd"] if p.exists()
    )
    result["seconds"] = time.perf_counter() - start + native.get("seconds", 0)
    return result


def run(out, count, seed, timeout):
    if count < 1 or timeout <= 0:
        raise ValueError("positive count and timeout required")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    files = out / "artifacts"
    files.mkdir()
    inp = out / "input.jsonl"
    raw = out / "native.jsonl"
    cases = list(generate(count, seed))
    write_rows(inp, cases)
    stamp = datetime.now(timezone.utc).isoformat()
    t = time.perf_counter()
    cpu = usage()
    with (out / "native.log").open("w") as log:
        proc = subprocess.run(
            [ROOT / "scripts/freecad-python", ROOT / "cadbench/freecad_worker.py", inp, raw, files],
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    if not raw.exists():
        raise RuntimeError(f"FreeCAD did not produce records. See {out}/native.log")
    native = {}
    for line in raw.read_text().splitlines():
        r = json.loads(line)
        if r["id"] in native:
            raise ValueError("duplicate native result")
        native[r["id"]] = r
    if native.keys() - {r["id"] for r in cases}:
        raise ValueError("unexpected native result")
    # Charge kernel initialization to the full batch, outside per-part timings.
    from . import geometry

    results = []

    def stream():
        for row in cases:
            record = check(
                row, native.get(row["id"], dict(ok=False, error="missing native result")), files
            )
            results.append(record)
            if len(results) % 100 == 0:
                print(f"Verified {len(results)}/{count}", flush=True)
            yield record

    write_rows(out / "checks.jsonl", stream())
    elapsed = time.perf_counter() - t
    cpu = usage() - cpu
    summary = summarize(results)
    accepted = summary["accepted"]
    summary.update(
        started_utc=stamp,
        host=info(),
        tolerances=dict(mm=geometry.MM, relative_volume=geometry.REL_VOLUME),
        seed=seed,
        source="procedural dimensional fixtures only",
        input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
        freecad_exit=proc.returncode,
        native_versions=sorted(
            {str((v.get("version"), v.get("occt_version"))) for v in native.values()}
        ),
        elapsed_seconds=elapsed,
        cpu_seconds=cpu,
        cpu_seconds_per_accepted=cpu / accepted if accepted else None,
        peak_main_mib=rss(),
        peak_child_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
        total_artifact_bytes=sum(r["bytes"] for r in results),
        by_kind={
            k: summarize([r for r in results if r["kind"] == k])
            for k in sorted({r["kind"] for r in cases})
        },
    )
    write_json(out / "summary.json", summary)
    print(f"{accepted}/{count} accepted in {elapsed:.1f}s. See {out}/summary.json")
    return int(proc.returncode != 0 or accepted != count)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=15)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--timeout", type=int, default=3600, help="FreeCAD batch timeout in seconds")
    args = p.parse_args()
    raise SystemExit(run(args.output, args.count, args.seed, args.timeout))
