"""Generate and verify family-separated procedural feature graphs and edit failures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

from . import native34, tools34

# Split by complete construction template before choosing any dimensions or errors.
# Feature tuples describe a mirrored pair at +/- pitch and one central feature.
FAMILIES = (
    ("slot_mount", "train", "slot_y", "bored_boss", "fillet"),
    ("socket_base", "train", "counterbore", "pocket", "chamfer"),
    ("guide", "train", "boss", "slot_x", None),
    ("inclined_mount", "train", "tilted_y", "recessed_boss", None),
    ("seat", "train", "countersink", "rectangle", "fillet"),
    ("locator", "train", "bored_boss", "square", None),
    ("oblique_guide", "test", "compound", "slot_y", "chamfer"),
    ("recessed_rail", "test", "recessed_boss", "slot_x", "fillet"),
)
SIZES = {
    "slot_x": dict(length="span", width="gauge"),
    "slot_y": dict(length="span", width="gauge"),
    "rectangle": dict(length="span", width="gauge"),
    "square": dict(side="gauge"),
    "boss": dict(diameter="outer", height="rise"),
    "bored_boss": dict(diameter="outer", height="rise", bore="gauge"),
    "recessed_boss": dict(diameter="outer", height="rise", bore="gauge", recess="drop"),
    "pocket": dict(diameter="outer", recess="drop"),
    "counterbore": dict(diameter="gauge", mouth="outer", recess="drop"),
    "countersink": dict(diameter="gauge", mouth="outer"),
    "tilted_y": dict(diameter="gauge", angle="slope"),
    "compound": dict(diameter="gauge", angle="slope", tilt="lean"),
}


def _request(pair, center, finish, i):
    p = dict(width=108 + 7 * i, depth=58 + 4 * (i % 3), thickness=10 + i % 4, gauge=6 + i * 0.5)
    links = dict(pitch=dict(source="width", scale=0.32, offset=-2))
    sizes = set(SIZES[pair].values()) | set(SIZES[center].values())
    for key, scale, offset in (("outer", 2, 3), ("span", 2.5, 6)):
        if key in sizes:
            links[key] = dict(source="gauge", scale=scale, offset=offset)
    for key, value in dict(rise=5 + i, drop=3 + i % 3, slope=12 + 2 * i, lean=-10 - i).items():
        if key in sizes:
            p[key] = value
    common = dict(y=0, x_from="center", y_from="center")
    features = [
        dict(kind=pair, x="pitch", mirror="x", **common, **SIZES[pair]),
        dict(kind=center, x=0, mirror="none", **common, **SIZES[center]),
    ]
    edits = [dict(width=p["width"] + 14), dict(gauge=p["gauge"] + 1)]
    request = dict(parameters=p, relations=links, features=features, edits=edits)
    if finish:
        p["finish_size"] = 1 + i % 2
        request["finish"] = dict(kind=finish, edges="vertical", size="finish_size")
    return request


def examples():
    for family, split, pair, center, finish in FAMILIES:
        for i in range(7):
            request = _request(pair, center, finish, i % 5)
            if i == 5:
                request["edits"][0] = dict(width=12)  # invalid clearance after edit
            if i == 6:
                request["relations"]["pitch"]["source"] = "pitch"  # cyclic dependency
            yield dict(family=family, split=split, request=request, valid=i < 5)


def _expected_error(request):
    # Only trusted generator inputs. Match the compiler exception inside the worker
    # so a missing runtime or isolation failure never counts as a correct rejection.
    from .unified_geometry import compile_graph

    try:
        compile_graph(request)
    except ValueError as exc:
        return "ValueError: " + str(exc)
    return None


def verify(row, folder):
    request = row["request"]
    expected = _expected_error(request)
    if (expected is None) != row["valid"]:
        raise ValueError("generator label disagrees with compiler")
    start = time.monotonic()
    trace = native34.execute(request, folder)
    seconds = time.monotonic() - start
    event = trace["attempts"][0]
    checks = event.get("inspection", {}).get("checks", [])
    if row["valid"]:
        matched = bool(trace["accepted"]) and len(checks) == 1 + len(request["edits"])
    else:
        log = folder / "build-1.log"
        lines = log.read_text(errors="replace").splitlines() if log.is_file() else []
        matched = (
            trace["accepted"] is None and event["status"] == "execution_error" and expected in lines
        )
    return dict(
        **row,
        source="procedural35",
        matched=matched,
        states=len(checks),
        seconds=round(seconds, 4),
        expected_error=expected,
        request_sha256=hashlib.sha256(tools34.encode(request).encode()).hexdigest(),
        trace=f"{folder.name}/trace.json",
        trace_sha256=tools34.digest(folder / "trace.json"),
    )


def verified(root, split):
    """Recheck one entire local partition before returning (manifest, trace) pairs."""
    if split not in ("train", "test"):
        raise ValueError("unknown partition")
    root = Path(root).resolve()
    manifest = (root / f"{split}.jsonl").read_text().splitlines()
    expected = [(i, row) for i, row in enumerate(examples()) if row["split"] == split]
    approved = []
    for (i, case), line in zip(expected, manifest, strict=True):
        row = json.loads(line)
        path = root / f"{i:03d}" / "trace.json"
        request = case["request"]
        if (
            any(row[k] != v for k, v in case.items())
            or row["matched"] is not True
            or row["source"] != "procedural35"
            or row["request_sha256"] != hashlib.sha256(tools34.encode(request).encode()).hexdigest()
            or row["trace"] != str(path.relative_to(root))
            or path.resolve() != path
            or row["trace_sha256"] != tools34.digest(path)
        ):
            raise ValueError("missing or changed corpus entry")
        trace = json.loads(path.read_text())
        (event,) = trace["attempts"]
        if (
            trace["schema"] != tools34.SCHEMA
            or trace["policy"] != "reviewed_native_v1"
            or trace["target"] != request
            or event["proposal"] != request
            or event["tool"] != "unified_native"
            or event["directory"] != "attempt-1"
        ):
            raise ValueError("unexpected native trace")
        if case["valid"]:
            report = event["inspection"]
            checks = report["checks"]
            names = [
                "part.py",
                "part.FCStd",
                "design.json",
                "result.json",
                "part.step",
                *[f"edit-{j}.step" for j in range(len(request["edits"]))],
            ]
            if (
                trace["accepted"] != "attempt-1/native"
                or event["status"] != "passed"
                or event["action"] != "accept"
                or report["ok"] is not True
                or row["expected_error"] is not None
                or row["states"] != len(checks)
                or [c["edit"] for c in checks] != [{}, *request["edits"]]
                or set(event["artifacts"]) != {"native/" + name for name in names}
            ):
                raise ValueError("invalid native approval")
            for name, digest in event["artifacts"].items():
                artifact = path.parent / "attempt-1" / name
                if artifact.resolve() != artifact or tools34.digest(artifact) != digest:
                    raise ValueError("changed native artifact")
        else:
            error = _expected_error(request)
            log = path.parent / "build-1.log"
            if (
                trace["accepted"] is not None
                or event["status"] != "execution_error"
                or event["action"] != "stop_for_review"
                or row["states"] != 0
                or row["expected_error"] != error
                or log.resolve() != log
                or error not in log.read_text(errors="replace").splitlines()
            ):
                raise ValueError("missing expected design rejection")
        approved.append((row, trace))
    return iter(approved)


def collect(root, jobs):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    cases = list(examples())
    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(verify, cases, [root / f"{i:03d}" for i in range(len(cases))]))
    summary = {"mismatches": sum(not r["matched"] for r in rows)}
    for split in ("train", "test"):
        subset = [r for r in rows if r["split"] == split and r["matched"]]
        summary[split] = dict(
            verified=sum(r["valid"] for r in subset),
            rejected=sum(not r["valid"] for r in subset),
            states=sum(r["states"] for r in subset),
        )
    for name in ("train", "test", "mismatches"):
        with (root / f"{name}.jsonl").open("x") as stream:
            for row in rows:
                if (row["split"] if row["matched"] else "mismatches") == name:
                    stream.write(tools34.encode(row) + "\n")
    tools34.save(root / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    os.umask(0o077)
    result = collect(args.output, args.jobs)
    print(result)
    return int(bool(result["mismatches"]))


if __name__ == "__main__":
    raise SystemExit(main())
