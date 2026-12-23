"""Run preflight, local baselines or an explicitly consented M1 route."""

import argparse
import json
import os
from pathlib import Path

from formacad.assist.client import Client, VENDORS, private
from formacad.bench.run import run, seal
from scripts import m1_cases, m1_baselines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("action", choices=["preflight", "prepare", "seal", "A", "B", "D"])
    parser.add_argument("--reviewed-checks", type=int, default=0)
    parser.add_argument("--vendor", choices=VENDORS)
    parser.add_argument("--name", default="trial")
    parser.add_argument("--split", choices=["development", "sealed"], default="development")
    opts = parser.parse_args()
    os.umask(0o077)
    folder = private(opts.folder)
    if opts.action in ("preflight", "prepare", "seal"):
        result = m1_cases.validate(folder)
        if opts.action in ("seal", "prepare"):
            seal(folder, opts.reviewed_checks, result, development=opts.action == "prepare")
    else:
        if (opts.action == "A") != (opts.vendor is None):
            parser.error("vendor required only on B and D")
        result = run(
            folder,
            opts.split,
            opts.action,
            m1_cases.read(folder / (opts.split + ".jsonl")),
            adapter=m1_baselines,
            client=Client(opts.vendor) if opts.vendor else None,
            run_name=opts.name,
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
