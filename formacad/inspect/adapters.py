"""Run a bounded CAD proposal, inspect exports independently and record each decision."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import formacad.kernel.mesh_tools as mesh_tools_module
import formacad.inspect.sandbox as sandbox_module
import formacad.kernel.solids as solids_module

FILES = {
    "cadquery": ("part.py", "part.step"),
    "occt": ("part.py", "part.step"),
    "freecad": ("part.py", "part.step", "part.FCStd"),
    "openscad": ("part.scad",),
    "blender": ("part.py", "part.blend"),
}
FIELDS = ("width", "length", "thickness", "diameter")
SCHEMA = "formacad.tools34.v1"


def dimensions(raw):
    if type(raw) is not dict or set(raw) != set(FIELDS):
        raise ValueError("supply exactly width, length, thickness and diameter in mm")
    if any(
        type(x) not in (int, float) or not 0 <= x <= 1000 or not math.isfinite(x)
        for x in raw.values()
    ):
        raise ValueError("expected bounded numeric dimensions")
    w, length, t, d = (raw[k] for k in FIELDS)
    if min(w, length, t) < 0.5 or (d and (d < 0.5 or min(w, length) - d < 0.5)):
        raise ValueError("plate, nonzero bore and remaining diametral clearance must be >=0.5 mm")
    return {k: float(raw[k]) for k in FIELDS}


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False)


def save(path, data):
    with path.open("x") as stream:
        stream.write(encode(data) + "\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect(work, target, log):
    # Isolated interpreter, read-only artifacts. Import only the reviewed inspector.
    code = """import json,sys,pathlib
sys.path.insert(0,sys.argv[1])
import inspect34
result=inspect34.inspect(pathlib.Path.cwd(),json.loads(sys.argv[2]))
print("REPORT "+json.dumps(result,allow_nan=False))
"""
    sandbox_module.launch(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            code,
            str(Path(__file__).resolve().parents[2] / "cadbench"),
            encode(target),
        ],
        work,
        log,
        readonly=True,
    )
    lines = [s[7:] for s in log.read_text(errors="replace").splitlines() if s.startswith("REPORT ")]
    if len(lines) != 1:
        raise ValueError("missing or ambiguous inspection report")
    return json.loads(lines[0])


def attempt(tool, proposal, target, root, index):
    work = root / f"attempt-{index}"
    work.mkdir(mode=0o700)
    start = time.monotonic()
    event = dict(tool=tool, proposal=proposal, directory=work.name, artifacts={})
    try:
        adapter = mesh_tools_module if tool in ("blender", "openscad") else solids_module
        argv = adapter.command(tool, proposal, work)
        sandbox_module.launch(argv, work, root / f"build-{index}.log")
        for name in (*FILES[tool], "part.stl"):
            path = work / name
            if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= 67108864:
                raise ValueError(f"missing or invalid {name}")
            event["artifacts"][name] = digest(path)
        report = inspect(work, target, root / f"inspect-{index}.log")
        event["inspection"] = report
        event["status"] = (
            "passed" if report["ok"] is True and report["errors"] == [] else "rejected"
        )
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        event.update(status="execution_error", error=str(exc))
    event["seconds"] = round(time.monotonic() - start, 4)
    return event


def run(tool, target, output, *, proposal=None):
    if tool not in FILES:
        raise ValueError("unsupported CAD tool")
    target = dimensions(target)
    proposal = target if proposal is None else dimensions(proposal)
    root = Path(output).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    trace = dict(
        schema=SCHEMA, target=target, policy="explicit_dimensions_v1", attempts=[], accepted=None
    )
    with (root / "events.jsonl").open("x") as stream:
        for i in (1, 2):
            event = attempt(tool, proposal, target, root, i)
            if event["status"] == "passed":
                trace["accepted"] = event["directory"]
                action = "accept"
            elif event["status"] == "rejected" and proposal != target and i == 1:
                action = "restore_requested_dimensions"
            else:
                action = "stop_for_review"
            event["action"] = action
            trace["attempts"].append(event)
            stream.write(encode(dict(schema=SCHEMA, target=target, event=event)) + "\n")
            stream.flush()
            if action != "restore_requested_dimensions":
                break
            proposal = target
    save(root / "trace.json", trace)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=FILES)
    parser.add_argument("--target", type=json.loads, required=True)
    parser.add_argument("--proposal", type=json.loads)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = run(args.tool, args.target, args.output, proposal=args.proposal)
    print(encode(result))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


# Historical attribute access for callers of the cadbench facade.
from formacad._compat import legacy_attributes as _legacy_attributes  # noqa: E402

__getattr__ = _legacy_attributes(
    globals(),
    {"mesh34": "mesh_tools_module", "sandbox34": "sandbox_module", "solid34": "solids_module"},
)
