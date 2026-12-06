"""Run disjoint unittest shards in fresh processes and verify complete discovery coverage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def flatten(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from flatten(test)
        else:
            yield test


def discover():
    loader = unittest.TestLoader()
    tests = list(flatten(loader.discover("tests", top_level_dir=".")))
    if loader.errors or not tests or len({t.id() for t in tests}) != len(tests):
        raise RuntimeError("Incomplete or duplicate discovery")
    return tests


def worker(path):
    import torch

    torch.set_num_threads(1)
    ids = json.loads(path.read_text())
    chosen = set(ids)
    suite = unittest.TestSuite(t for t in discover() if t.id() in chosen)
    if [t.id() for t in suite] != ids:
        raise RuntimeError("Discovery changed")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.testsRun != len(ids):
        return 1
    path.with_suffix(".result").write_text(json.dumps(dict(ids=ids, skipped=len(result.skipped))))
    return 0


def launch(path):
    with path.with_suffix(".log").open("x") as log:
        return subprocess.run(
            [sys.executable, __file__, "--worker", str(path)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--shards", type=int, default=12)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("run from the repository root")
    os.umask(0o077)
    sys.path.insert(0, str(ROOT))
    os.environ["PYTHONPATH"] = str(ROOT)
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VTK_SMP_MAX_THREADS",
    ):
        os.environ[key] = "1"
    if args.worker:
        return worker(args.worker)
    if not args.output or min(args.jobs, args.shards) < 1:
        parser.error("provide a fresh private output directory and positive counts")
    from formacad.data.private_io import private_output

    private_output(args.output)
    ids = [t.id() for t in discover()]
    paths = []
    for index in range(min(args.shards, len(ids))):
        path = args.output / f"{index}.json"
        path.write_text(json.dumps(ids[index :: args.shards]))
        paths.append(path)
    with ThreadPoolExecutor(args.jobs) as executor:
        codes = list(executor.map(launch, paths))
    if any(codes):
        print("Failed shards", sum(bool(code) for code in codes))
        return 1
    results = [json.loads(path.with_suffix(".result").read_text()) for path in paths]
    actual = sorted(key for result in results for key in result["ids"])
    if actual != sorted(t.id() for t in discover()):
        raise RuntimeError("Final discovery differs from the tested suite")
    print(json.dumps(dict(discovered=len(actual), skipped=sum(r["skipped"] for r in results))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
