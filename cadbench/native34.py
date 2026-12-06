"""Execute an explicitly reviewed FormaCAD feature request through both native builders."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import sandbox34, tools34


def execute(request, output):
    if (
        type(request) is not dict
        or not {"parameters", "features"} <= request.keys()
        or set(request) - {"parameters", "features", "relations", "finish", "edits"}
        or not isinstance(request.get("edits", []), list)
        or len(request.get("edits", [])) > 16
        or len(tools34.encode(request)) > 65536
    ):
        raise ValueError("expected a reviewed feature request with at most 16 edit states")
    root = Path(output).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    work = root / "attempt-1"
    work.mkdir(mode=0o700)
    tools34.save(work / "request.json", request)
    code = """import sys,json,pathlib
sys.path.insert(0,sys.argv[1])
from cadbench import unified_geometry
unified_geometry.export(json.loads(pathlib.Path('request.json').read_text()),pathlib.Path('native'))
"""
    event = dict(
        tool="unified_native",
        proposal=request,
        directory=work.name,
        artifacts={},
        action="stop_for_review",
        status="execution_error",
    )
    trace = dict(
        schema=tools34.SCHEMA,
        target=request,
        policy="reviewed_native_v1",
        attempts=[event],
        accepted=None,
    )
    try:
        sandbox34.launch(
            [sys.executable, "-I", "-B", "-c", code, str(sandbox34.ROOT)],
            work,
            root / "build-1.log",
            unified=True,
        )
        out = work / "native"
        report = json.loads((out / "result.json").read_text())
        if report["ok"] is not True or len(report["checks"]) != 1 + len(request.get("edits", [])):
            raise ValueError("native verification incomplete")
        for name in [
            "part.py",
            "part.FCStd",
            "design.json",
            "result.json",
            *[r["step"] for r in report["checks"]],
        ]:
            path = out / name
            if path.resolve().parent != out or not path.is_file() or not path.stat().st_size:
                raise ValueError("missing or unsafe native artifact")
            event["artifacts"]["native/" + name] = tools34.digest(path)
        event.update(inspection=report, status="passed", action="accept")
        trace["accepted"] = work.name + "/native"
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        event["error"] = str(exc)
    tools34.save(root / "trace.json", trace)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    trace = execute(json.loads(args.reviewed.read_text()), args.output)
    print(trace["accepted"] or "Stopped for review. Inspect the private trace and log.")
    return 0 if trace["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
