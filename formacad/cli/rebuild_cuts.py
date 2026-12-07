"""Rebuild the three synthetic cut studies from source, or verify a retained run."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from formacad.data.private_io import private_output, read_unique


def stages(root, workers, verify):
    first, second, third = [root / name for name in ("original", "expanded", "requests")]
    for folder, generator, study, inputs in (
        (first, "compound_examples", "cut_study", []),
        (second, "visibility", "visibility", [first / "data", first / "study"]),
        (third, "recapture", "recapture", [first / "data", second / "data", second / "study"]),
    ):
        data = folder / "data"
        if not verify:
            yield ["formacad.data." + generator, data, "--workers", str(workers)]
        replay = ["formacad.eval." + study, *inputs, data, folder / "study"]
        if not verify:
            yield replay
        yield [*replay, "--verify"]


def hashes(root):
    result = {}
    for name in ("original", "expanded", "requests"):
        folder = root / name
        weights = ["request"] if name == "requests" else ["4601", "4602"]
        for path in (
            folder / "data/manifest.json",
            folder / "study/summary.json",
            folder / "study/evidence.json",
            *(folder / "study" / (key + ".pt") for key in weights),
        ):
            result[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def run(root, workers, verify):
    if not verify:
        private_output(root)
    env = dict(
        os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]), CUDA_VISIBLE_DEVICES=""
    )
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VTK_SMP_MAX_THREADS",
    ):
        env[key] = "1"
    for index, command in enumerate(stages(root, workers, verify)):
        destination = subprocess.DEVNULL if verify else (root / f"stage-{index}.log").open("x")
        try:
            subprocess.run(
                [sys.executable, "-m", *command],
                env=env,
                check=True,
                stdout=destination,
                stderr=subprocess.STDOUT,
            )
        finally:
            if not verify:
                destination.close()
    receipt = root / "receipt.json"
    current = hashes(root)
    if verify:
        if read_unique(receipt) != current:
            raise ValueError("changed release")
    else:
        receipt.write_text(json.dumps(current, sort_keys=True))
    return dict(studies=3, fits=5, artifacts=len(current), replayed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    try:
        result = run(args.output.resolve(), args.workers, args.verify)
    except Exception:
        parser.exit(
            1, "Rebuild or verification failed. Inspect local inputs and private stage logs.\n"
        )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
