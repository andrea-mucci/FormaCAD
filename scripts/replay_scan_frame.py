"""Portable rescoring of previously released synthetic test programs.

Export only ordered numeric CAD drafts and grammar tokens. Supply the scorer hash
from a passing local sanity run. Import verifies every regenerated observation,
source program and draft pair against the original local seals before tallying.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

from formacad.data.private_io import disable_crash_dumps, read_unique
from formacad.kernel import deadline, program
from formacad.kernel.axial_program import require
from scripts import check_scan_frame as study
from scripts.check_readability import folder, warm, write


def strip(root, index):
    _, pairs, _ = study.originals(root, index)
    for pair in pairs:
        for code in pair:
            if code is None:
                continue
            require(type(code) is list, "unexpected draft")
            for row in code:
                require(type(row) is list and row[0] in program.SPEC, "unexpected operation")
                for name, value in zip(program.SPEC[row[0]], row[1:], strict=True):
                    require(
                        value in program.FACES if name == "face" else type(value) in (int, float),
                        "unexpected draft field",
                    )
    return pairs


def worker(job):
    output, index, pairs = job
    path = output / f"{index}.json"
    if not path.exists():
        write(path, deadline.bounded(180, study.regenerate, index, pairs))
    result = read_unique(path)
    require(
        result["scorer"] == study.fingerprint() and result["drafts"] == study.digest_json(pairs),
        "stale result",
    )
    return result


def checked_gate(root):
    gate = read_unique(root / "sanity" / "summary.json")
    require(
        gate["n"] == 500 and gate["passed"] and gate["scorer"] == study.fingerprint(),
        "missing score sanity",
    )
    return gate["scorer"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "run", "import"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--archive", type=Path, help="Local Gen-57 eval directory")
    parser.add_argument("--root", type=Path, help="Local directory containing sanity results")
    parser.add_argument("--scorer", help="Scorer digest issued by a passing local gate")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.umask(0o077)
    disable_crash_dumps()
    root = args.directory
    folder(root)
    if args.action == "export":
        write(root / "drafts.json", [strip(args.archive, i) for i in range(2000)])
    elif args.action == "run":
        require(args.scorer == study.fingerprint(), "supply matching approved scorer")
        drafts = read_unique(root / "drafts.json")
        require(len(drafts) == 2000, "incomplete draft bank")
        output = root / "temporary"
        folder(output)
        jobs = ((output, i, pairs) for i, pairs in enumerate(drafts))
        rows = []
        with ProcessPoolExecutor(args.workers, initializer=warm) as pool:
            for row in pool.map(worker, jobs, buffersize=args.workers * 2):
                rows.append(row)
                if len(rows) % 50 == 0:
                    print(len(rows), flush=True)
        write(root / "scores.json", rows)
    else:
        digest = checked_gate(args.root)
        results = read_unique(root / "scores.json")
        require(len(results) == 2000, "incomplete results")
        rows = [
            study.reconcile(*study.originals(args.archive, i), row) for i, row in enumerate(results)
        ]
        out = args.root / "replay"
        folder(out)
        for i, batch in enumerate(rows):
            write(out / f"{i}.json", batch)
        write(out / "summary.json", dict(study.replay_summary(rows), scorer=digest))
        print("Verified 2000 captures and all three seeds.")


if __name__ == "__main__":
    main()
