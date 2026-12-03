#!/usr/bin/env python3
"""Create the standalone Runpod upload from an explicit list of project files."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "RUNPOD.md",
    "cadbench/__init__.py",
    "cadbench/forecast.py",
    "cadbench/runpod.py",
    "cadbench/train.py",
    "results/cad/summary.json",
)


def build(output: Path) -> None:
    payload = {}
    for name in FILES:
        path = ROOT / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"Expected a regular project file at {path}")
        payload[name] = path.read_bytes()
    payload["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in payload.items()
    ).encode("ascii")

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with ZipFile(staging, "w") as archive:
            for name, data in payload.items():
                # ZipInfo defaults to a fixed 1980 timestamp, independent of file mtimes.
                entry = ZipInfo("cad4090/" + name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Upload archive path (.zip)")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("Choose a .zip output path")
    try:
        build(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
