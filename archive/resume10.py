"""Checkpoint a Gen-10 regression locally, with the same scoring and output as bench10."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory, NamedTemporaryFile

from . import bench10 as bench
from .hybrid_native import require


def path_string(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported task value {type(value)}")


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False, default=path_string).encode()
    return hashlib.sha256(data).hexdigest()


def environment(sources, bench=bench):
    root = Path(__file__).resolve().parents[1]
    files = [
        *(root / "cadbench").glob("*.py"),
        *(root / "formacad").rglob("*.py"),
        *sources.rglob("*"),
    ]
    return digest(
        dict(
            baseline=bench.PIN,
            weights=bench.weights(),
            files={str(p): bench.base.b.digest(p) for p in files if p.is_file()},
        )
    )


def cached(pair, *, folder, evaluate=None):
    key = digest(pair)
    path = folder / (key + ".json")
    if path.exists():
        saved = json.loads(path.read_text())
        require(saved["digest"] == digest([key, saved["row"]]), "Damaged checkpoint " + str(path))
        return saved["row"]
    row = (evaluate or bench.evaluate)(pair)
    record = dict(row=row, digest=digest([key, row]))
    with NamedTemporaryFile("w", dir=folder, delete=False) as temp:
        json.dump(record, temp, allow_nan=False)
    Path(temp.name).replace(path)
    return row


def run(args, bench=bench):
    token = environment(args.sources, bench)
    folder = args.cache / token
    folder.mkdir(parents=True, exist_ok=True)
    print("Local case directory", folder, flush=True)
    with TemporaryDirectory() as tmp:
        scratch = argparse.Namespace(
            sources=args.sources, jobs=args.jobs, output=Path(tmp), verify=False
        )
        bench.bench8.run_comparison(
            scratch,
            bench.BASELINE,
            bench.PIN,
            bench.weights,
            partial(cached, folder=folder, evaluate=bench.evaluate),
            bench.summary,
        )
        checks = bench.check8.run(bench.model())
        (Path(tmp) / "check.json").write_text(
            json.dumps(checks, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        require(token == environment(args.sources, bench), "Inputs changed during the run")
        if not args.verify:
            args.output.mkdir(parents=True, exist_ok=True)
        for src in Path(tmp).iterdir():
            dest = args.output / src.name
            if args.verify or dest.exists():
                require(dest.read_bytes() == src.read_bytes(), "Different " + str(dest))
            else:
                with dest.open("xb") as f:
                    f.write(src.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
